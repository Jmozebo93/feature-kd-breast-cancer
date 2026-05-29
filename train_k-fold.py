import os
from xml.parsers.expat import model
import numpy as np
import torch
import time
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use a non-interactive backend
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay , classification_report , roc_curve, auc, f1_score, precision_score, recall_score
import matplotlib.pyplot as plt
from models import BCDNet
from efficientnet_pytorch import EfficientNet  # Import EfficientNet
from torchvision.models import shufflenet_v2_x1_0, ShuffleNet_V2_X1_0_Weights
#from models.efficientNet import EfficientNetB0  # Import the custom EfficientNetB0 model
from models.MobileNet_v3_small import MobileNetV3Small  # Import MobileNetV3Small
from tqdm import tqdm
from modules.optimizer import Adam, SGD
from torch.optim import AdamW
from modules.scheduler import StepLR, CosineAnnealingLR
from modules.data_loader import BCDDataset, TrainLoader, ValLoader
from modules import data_loader
from utils.visualize import plot_loss_accuracy
import torch.cuda.amp as amp
from torchvision import transforms
from torch.utils.data import ConcatDataset, Subset
from sklearn.model_selection import KFold
import psutil  # Import psutil for memory usage information

# Clear GPU memory
torch.cuda.empty_cache()

# Fix random seeds for reproducibility
SEED = 123
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
np.random.seed(SEED)

# Prepare the device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def model_size_info(model, temp_path="temp_model.pth"):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Model Parameters: Total={total_params}, Trainable={trainable_params}')
    print(f'CPU RAM Usage: {psutil.virtual_memory().used / (1024 ** 3):.2f} GB used out of {psutil.virtual_memory().total / (1024 ** 3):.2f} GB')
    # Save and reload the model to get the file size
    torch.save(model.state_dict(), temp_path)
    file_size = os.path.getsize(temp_path) / (1024 ** 2)  # Size in MB
    print(f'Model file size (state_dict): {file_size:.2f} MB')
    try:
        os.remove(temp_path)
    except Exception:
        pass
    print(f"Model Size on Disk: {file_size:.2f} MB")
def gpu_memory_probe(model, device, input_size=(1, 3, 224, 224)):
        if not torch.cuda.is_available():
            print('CUDA not available - skipping GPU probe')
            return
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            dummy = torch.randn(*input_size, device=device)
            model.eval()
            with torch.no_grad():
                _ = model(dummy)
            print(f'GPU mem allocated: {torch.cuda.memory_allocated()/1024**2:.1f} MB')
            print(f'GPU peak allocated: {torch.cuda.max_memory_allocated()/1024**2:.1f} MB')
            print(f'GPU mem reserved: {torch.cuda.memory_reserved()/1024**2:.1f} MB')
            print(f'GPU peak reserved: {torch.cuda.max_memory_reserved()/1024**2:.1f} MB')
        except Exception as e:
            print(f'GPU probe failed: {e}')


# Create the dataset
dataset = BCDDataset('./data', data_loader.transformation)
train_set, val_set, test_set = data_loader.split(dataset)

# Create the checkpoints path
os.makedirs('./checkpoints', exist_ok=True)

# Model factory to avoid duplicate
def make_model_instance(model_type):
    # instantiate a fresh model for this fold
    if model_type == 'BCDNet':
        net = BCDNet.model
    elif model_type == 'efficientnet':
        net = EfficientNet.from_pretrained('efficientnet-b0', num_classes=2)
    elif model_type == 'shufflenet':
        net = shufflenet_v2_x1_0(weights=ShuffleNet_V2_X1_0_Weights.DEFAULT)
        net.fc = torch.nn.Linear(net.fc.in_features, 2)
    elif model_type == 'mobilenet_v3_small':
        net = MobileNetV3Small(num_classes=2)
    else:
        raise ValueError(f'Invalid model {model_type}')
    return net

# Define the main function
def main(epochs, batch_size, optimizer_type, lr, scheduler_type, model_type, target_accuracy=99, n_splits=5):
    combined = ConcatDataset([train_set, val_set])
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=SEED)

    # pooled containers for final aggregated reporting
    pooled_labels = []
    pooled_preds = []
    pooled_probs = []
    per_fold_metrics = []
    out_dir = './results'
    os.makedirs(out_dir, exist_ok=True)
    fold_results = []

    all_train_losses = []
    all_val_losses = []
    all_train_accs = []
    all_val_accs = []
    max_epochs_seen = 0

    best_overall_acc = 0.0
    best_overall_state = None
    best_overall_fold = None

    for fold, (train_idx, val_idx) in enumerate(kf.split(range(len(combined))), start=1):
        print(f'\n===== Fold {fold}/{n_splits} =====')
        train_subset = Subset(combined, train_idx)
        val_subset = Subset(combined, val_idx)

        num_workers = min(8, os.cpu_count() or 4)
        train_loader = TrainLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
        val_loader = ValLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

        net = make_model_instance(model_type)
        #net.to(device)
        if torch.cuda.device_count() > 1:
            net = torch.nn.DataParallel(net)
        net.to(device)

        model_size_info(net, temp_path=f"temp_model_fold{fold}.pth")
        gpu_memory_probe(net, device)

        params = net.parameters()

        if optimizer_type == 'Adam':
            optimizer = Adam(params, lr=lr)
        elif optimizer_type == 'SGD':
            optimizer = SGD(params, lr=lr)
        else:
            raise ValueError(f'Invalid optimizer {optimizer_type}')

        if scheduler_type == 'StepLR':
            scheduler = StepLR(optimizer, step_size=10, gamma=0.1)
        elif scheduler_type == 'CosineAnnealingLR':
            scheduler = CosineAnnealingLR(optimizer, T_max=55, eta_min=0)
        else:
            raise ValueError(f'Invalid scheduler {scheduler_type}')

        loss_fn = torch.nn.CrossEntropyLoss()

        num_epochs = epochs
        best_acc = 0.0
        train_loss_values = []
        val_loss_values = []
        train_acc_values = []
        val_acc_values = []
        val_epochs = []

        start_time = time.time()
        scaler = torch.amp.GradScaler("cuda")

        for epoch in range(num_epochs):
            net.train()
            train_loss = 0
            correct = 0
            total = 0
            loop = tqdm(train_loader, total=len(train_loader), dynamic_ncols=True)
            for images, labels in loop:
                images = images.to(device)
                labels = labels.to(device)
                optimizer.zero_grad()
                with torch.amp.autocast("cuda"):
                    outputs = net(images)
                    loss = loss_fn(outputs, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                train_accuracy = 100 * correct / total
                loop.set_description(f'Training [{epoch + 1}/{num_epochs}]')
                loop.set_postfix(loss=train_loss / total, accuracy=train_accuracy)  
            scheduler.step()

            train_loss /= len(train_loader)
            train_loss_values.append(train_loss)
            train_acc_values.append(train_accuracy)

            val_accuracy = 0.0
            val_loss = 0.0

            if (epoch + 1) % 5 == 0:
                net.eval()
                val_loss = 0
                correct = 0
                total = 0
                all_labels = []
                all_preds = []
                all_probs = []
                with torch.no_grad():
                    loop = tqdm(val_loader, total=len(val_loader), dynamic_ncols=True)
                    for images, labels in loop:
                        images = images.to(device)
                        labels = labels.to(device)
                        outputs = net(images)
                        loss = loss_fn(outputs, labels)
                        val_loss += loss.item()
                        probs = torch.softmax(outputs, dim=1)[:, 1].detach().cpu().tolist()
                        _, predicted = torch.max(outputs.data, 1)
                        total += labels.size(0)
                        correct += (predicted == labels).sum().item()
                        # convert to python lists directly (safe, minimal copies)
                        all_labels.extend(labels.detach().cpu().tolist())
                        all_preds.extend(predicted.detach().cpu().tolist())
                        all_probs.extend(probs)
                        val_accuracy = 100 * correct / total
                        loop.set_description(f'Val [{epoch + 1}/{num_epochs}]')
                        loop.set_postfix(loss=val_loss / total, accuracy=val_accuracy) 

                val_loss /= len(val_loader)
                val_loss_values.append(val_loss)
                val_acc_values.append(val_accuracy)
                val_epochs.append(epoch + 1)

                if val_accuracy > best_acc:
                    best_acc = val_accuracy
                    sd = net.module.state_dict() if isinstance(net, torch.nn.DataParallel) else net.state_dict()
                    sd_cpu = {k: v.cpu() for k, v in sd.items()}
                    #update overall best if improved
                    if best_acc > best_overall_acc:
                        best_overall_acc = best_acc
                        best_overall_state = sd_cpu
                        best_overall_fold = fold

            if val_accuracy >= target_accuracy:
                print(f'Fold {fold}: target accuracy reached at epoch {epoch + 1}')
                break

        end_time = time.time()
        print(f'Fold {fold} training time: {end_time - start_time:.2f}s')

        fold_results.append(best_acc)

        all_train_losses.append(list(train_loss_values) if 'train_loss_values' in locals() else [])
        all_val_losses.append(list(val_loss_values) if 'val_loss_values' in locals() else [])
        all_train_accs.append(list(train_acc_values) if 'train_acc_values' in locals() else [])
        all_val_accs.append(list(val_acc_values) if 'val_acc_values' in locals() else [])
        max_epochs_seen = max(max_epochs_seen, len(train_loss_values))

        # after each fold: print per-fold list and pooled aggregated report
        print(f'K-Fold results per fold: {fold_results}')
        print(f'Mean val acc: {np.mean(fold_results):.2f}  Std: {np.std(fold_results):.2f}')

        # append this fold's results into pooled containers
        if 'all_labels' in locals() and len(all_labels) > 0:
            pooled_labels.extend(all_labels)
            pooled_preds.extend(all_preds)
            if len(all_probs) == len(all_labels):
                pooled_probs.extend(all_probs)

            per_fold_metrics.append({
                'fold': fold,
                'best_val_acc': best_acc,
                'last_val_acc': val_accuracy,
                'val_samples': len(all_labels)
            })

            print(f'Fold {fold} — best_val_acc: {best_acc:.2f}, last_val_acc: {val_accuracy:.2f}, samples: {len(all_labels)}')

            

        # cleanup per-fold locals
        if 'all_labels' in locals(): del all_labels
        if 'all_preds' in locals(): del all_preds
        if 'all_probs' in locals(): del all_probs

    # after all folds: print per-fold list and pooled aggregated report
    print(f'K-Fold results per fold: {fold_results}')
    print(f'Mean val acc: {np.mean(fold_results):.2f}  Std: {np.std(fold_results):.2f}')

    # save single best checkpoint across all folds (if any)
    if best_overall_state is not None:
        best_path = os.path.join('./checkpoints', f'{model_type}_best_fold{best_overall_fold}.pth')
        torch.save(best_overall_state, best_path)
        print(f'Saved overall best checkpoint: {best_path}  (val acc: {best_overall_acc:.2f}, fold: {best_overall_fold})')

    # pooled aggregated metrics and plots
    if len(pooled_labels) > 0:
        print('\nPooled classification report (all folds concatenated):')
        print(classification_report(pooled_labels, pooled_preds, target_names=['Benign', 'Malignant']))

        cm = confusion_matrix(pooled_labels, pooled_preds)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        plt.figure(figsize=(6,6))
        disp.plot()
        plt.title(f'{model_type} Pooled Confusion Matrix')
        plt.savefig(os.path.join(out_dir, f'{model_type}_pooled_confusion.png'), bbox_inches='tight')
        plt.close()

        # pooled numeric summary
        acc_overall = (np.array(pooled_preds) == np.array(pooled_labels)).mean() * 100
        prec_overall = precision_score(pooled_labels, pooled_preds, zero_division=0)
        rec_overall = recall_score(pooled_labels, pooled_preds, zero_division=0)
        f1_overall = f1_score(pooled_labels, pooled_preds, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(pooled_labels, pooled_preds).ravel() if len(np.unique(pooled_labels)) == 2 else (0,0,0,0)
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        print(f'Pooled accuracy: {acc_overall:.2f}%')
        print(f'Pooled precision: {prec_overall:.3f}')
        print(f'Pooled recall: {rec_overall:.3f}')
        print(f'Pooled F1: {f1_overall:.3f}')
        print(f'Pooled specificity: {specificity:.3f}')

    # pooled ROC/AUC using pooled_probs if available
    if len(pooled_probs) == len(pooled_labels) and len(np.unique(pooled_labels)) == 2:
        import numpy as _np
        # sanitize pooled arrays before ROC/AUC
        y = _np.array(pooled_labels)
        probs = _np.array(pooled_probs)
        if probs.size != y.size:
            print(f'Warning: pooled_probs length {probs.size} != pooled_labels length {y.size} -> skipping ROC/AUC')
        else:
            finite_mask = _np.isfinite(probs)
            if not finite_mask.all():
                removed = int((~finite_mask).sum())
                print(f'Warning: removed {removed} non-finite pooled_probs entries before ROC/AUC')
                y = y[finite_mask]; probs = probs[finite_mask]
            if y.size == 0:
                print('Warning: no valid pooled samples for ROC/AUC -> skipping')
            elif len(_np.unique(y)) < 2:
                print('Warning: only one class present after sanitization -> skipped pooled ROC/AUC')
            else:
                fpr, tpr, _ = roc_curve(y, probs)
                roc_auc = auc(fpr, tpr)
                plt.figure(figsize=(6,6))
                plt.plot(fpr, tpr, label=f'Pooled AUC={roc_auc:.3f}')
                plt.plot([0,1],[0,1],'--', color='gray')
                plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
                plt.title(f'{model_type} Pooled ROC')
                plt.legend()
                plt.savefig(os.path.join(out_dir, f'{model_type}_pooled_roc.png'), bbox_inches='tight')
                plt.close()

            try:
                import numpy as _np
                import matplotlib.pyplot as _plt

                if 'all_train_losses' in locals() and len(all_train_losses) > 0:
                    def _pad_and_stack(list_of_lists, max_len):
                        arr = _np.full((len(list_of_lists), max_len), _np.nan, dtype=_np.float32)
                        for i, lst in enumerate(list_of_lists):
                            if lst:
                                L = min(len(lst), max_len)
                                arr[i, :L] = _np.array(lst[:L], dtype=_np.float32)
                        return arr

                    max_epochs = max_epochs_seen if 'max_epochs_seen' in locals() else 0
                    if max_epochs > 0:
                        tl_arr = _pad_and_stack(all_train_losses, max_epochs)
                        ta_arr = _pad_and_stack(all_train_accs, max_epochs)
                        vl_arr = _pad_and_stack(all_val_losses, max_epochs)
                        va_arr = _pad_and_stack(all_val_accs, max_epochs)

                        epochs = _np.arange(1, max_epochs + 1)

                        def _mean_std_plot(ax, x, data, label, color):
                            mean = _np.nanmean(data, axis=0)
                            std = _np.nanstd(data, axis=0)
                            ax.plot(x, mean, label=label, color=color)
                            ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.2)

                        fig, axs = _plt.subplots(1, 2, figsize=(12, 4))

                        if not _np.all(_np.isnan(tl_arr)):
                            _mean_std_plot(axs[0], epochs, tl_arr, 'train_loss', 'tab:blue')
                        if not _np.all(_np.isnan(vl_arr)):
                            _mean_std_plot(axs[0], epochs, vl_arr, 'val_loss', 'tab:orange')
                        axs[0].set_title('Loss (k-fold mean ± std)'); axs[0].set_xlabel('Epoch'); axs[0].legend()

                        if not _np.all(_np.isnan(ta_arr)):
                            _mean_std_plot(axs[1], epochs, ta_arr, 'train_acc', 'tab:blue')
                        if not _np.all(_np.isnan(va_arr)):
                            _mean_std_plot(axs[1], epochs, va_arr, 'val_acc', 'tab:orange')
                        axs[1].set_title('Accuracy (k-fold mean ± std)'); axs[1].set_xlabel('Epoch'); axs[1].legend()

                        _plt.tight_layout()
                        _plt.savefig(os.path.join(out_dir, f'{model_type}_pooled_loss_acc.png'), bbox_inches='tight')
                        _plt.close(fig)
                        print('Saved pooled loss/accuracy plot:', os.path.join(out_dir, f'{model_type}_pooled_loss_acc.png'))
                    else:
                        print('No epoch history -> skipped pooled loss/accuracy plot')
                else:
                    print('No per-fold histories collected -> skipped pooled loss/accuracy plot')
            except Exception:
                import traceback as _tb
                print('Error while saving pooled loss/accuracy plot:')
                _tb.print_exc()
    else:
        print('Pooled probabilities not available or only one class present; skipped pooled ROC/AUC.')

        # mean/std of per-fold best accuracies
        if per_fold_metrics:
            accs = [m['best_val_acc'] for m in per_fold_metrics]
            print(f'Per-fold best val acc mean/std: {np.mean(accs):.3f} / {np.std(accs):.3f}')

    return
# Call the main function
if __name__ == '__main__':
    main(55, 128, 'Adam', 0.001, 'StepLR', 'BCDNet', target_accuracy=99, n_splits=5) 
  