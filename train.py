import os
from xml.parsers.expat import model
import numpy as np
import torch 
import torch.nn as nn
import time
import gc
from thop import profile
from fvcore.nn import FlopCountAnalysis
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay , classification_report , roc_curve, auc, f1_score, precision_score, recall_score, precision_recall_curve, average_precision_score, roc_auc_score
import matplotlib.pyplot as plt
from models import BCDNet
from torchvision.models import mobilenet_v2 # Import MobileNetV2
from torchvision.models import mobilenet_v3_large, mobilenet_v3_small
from efficientnet_pytorch import EfficientNet  # Import EfficientNet
from torchvision.models import shufflenet_v2_x1_0, ShuffleNet_V2_X1_0_Weights
#from models.efficientNet import EfficientNetB0  # Import the custom EfficientNetB0 model
from models.MobileNet_v3_small import MobileNetV3Small  # Import MobileNetV3Small
#from models.MobileNet_v3_trim import MobileNetV3Small  # Import the trimmed MobileNetV3Small
#from models.MobileNet_v3_DeepLab import MobileNet_V3_Small
from models.Custom_studentNN import CustomStudentNN
from tqdm import tqdm
from modules.optimizer import Adam, SGD
from torch.optim import AdamW
from modules.scheduler import StepLR, CosineAnnealingLR
from modules.data_loader import BCDDataset, TrainLoader, ValLoader
from modules import data_loader
from utils.visualize import plot_loss_accuracy
import torch.cuda.amp as amp
from torchvision import transforms
from torch.utils.data import ConcatDataset # Import ConcatDataset
import psutil  # Import psutil for memory usage information
from sklearn.model_selection import train_test_split # Import train_test_split
from torch.utils.data import Subset # Import Subset for creating subsets of the dataset

# Clear GPU memory
gc.collect()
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
# Function to compute FLOPs, parameters, and latency
def compute_efficiency_metrics(model, device, input_size=(1, 3, 224, 224)):
    model_for_eval = model.module if isinstance(model, torch.nn.DataParallel) else model
    model_for_eval = model_for_eval.to(device)
    model_for_eval.eval()

    dummy = torch.randn(*input_size).to(device)

    # True parameter count (not just trainable)
    params = sum(p.numel() for p in model_for_eval.parameters())
    print(f"Total Parameters: {params / 1e6:.4f} M")

    # FLOPs and parameters
    #flops, params = profile(model_for_eval, inputs=(dummy,), verbose=False)

    # FLOPs with fvcore
    flops_analyzer = FlopCountAnalysis(model_for_eval, dummy)
    flops = flops_analyzer.total()

    # Warm-up
    with torch.no_grad():
        for _ in range(20):
            _ = model_for_eval(dummy)

    if device.type == "cuda":
        torch.cuda.synchronize()

    # Latency
    start = time.time()
    with torch.no_grad():
        for _ in range(100):
            _ = model_for_eval(dummy)

    if device.type == "cuda":
        torch.cuda.synchronize()

    end = time.time()
    latency_ms = (end - start) / 100 * 1000

    print("\n================ Efficiency Metrics ================\n")
    print(f"Total Parameters: {params / 1e6:.4f} M")
    print(f"FLOPs: {flops / 1e9:.4f} GFLOPs")
    print(f"Inference Latency: {latency_ms:.3f} ms/image")
    print("\n===================================================\n")

    return flops, params, latency_ms


# Create the dataset
dataset = BCDDataset('./data', data_loader.transformation)

# Split dataset
train_set, val_set, test_set = data_loader.split(dataset) 


# Create the checkpoints path
os.makedirs('./checkpoints', exist_ok=True)

# Define the main function
def main(epochs, batch_size, optimizer_type, lr, scheduler_type, model_type, target_accuracy=99):
    # Create the TrainLoader and ValLoader
    train_loader = TrainLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=16, pin_memory=True) 
    val_loader = ValLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=16, pin_memory=True) 

    # Create the model
    if model_type == 'BCDNet':
        net = BCDNet.model
  
    elif model_type == 'efficientnet':
        net = EfficientNet.from_pretrained('efficientnet-b0', num_classes=2) 
        #net = EfficientNetB0(num_classes=2, freeze_layers= True)  
    elif model_type == 'shufflenet':
       net = shufflenet_v2_x1_0(weights=ShuffleNet_V2_X1_0_Weights.DEFAULT) 
       net.fc = torch.nn.Linear(net.fc.in_features, 2)
    elif model_type == 'mobilenet_v3_small':
        net = MobileNetV3Small(num_classes=2)
    elif model_type == 'custom_student':
        net = CustomStudentNN(num_classes=2, width=0.5)
    else:
        raise ValueError(f'Invalid model {model_type}')


    net.to(device)
    if torch.cuda.device_count() > 1:
        net = torch.nn.DataParallel(net)
    model_size_info(net, temp_path="temp_model.pth")
    gpu_memory_probe(net, device)
    params = net.parameters()
    

    # Create the optimizer
    if optimizer_type == 'Adam':
        optimizer = Adam(params, lr=lr) 
    elif optimizer_type == 'SGD':
        optimizer = SGD(params, lr=lr)
    else:
        raise ValueError(f'Invalid optimizer {optimizer_type}')

    # Create the scheduler
    if scheduler_type == 'StepLR':
        scheduler = StepLR(optimizer, step_size=10, gamma=0.1) 
    elif scheduler_type == 'CosineAnnealingLR':
        scheduler = CosineAnnealingLR(optimizer, T_max=55, eta_min=0)
    else:
        raise ValueError(f'Invalid scheduler {scheduler_type}')

    # Define the loss function
    loss_fn = torch.nn.CrossEntropyLoss()

    # Train the model
    # Define the Training parameters
    num_epochs = epochs
    best_acc = 0.0
    train_loss_values = []
    val_loss_values = []
    train_acc_values = []
    val_acc_values = []
    val_epochs = []  # To store the epochs where validation was performed

    # record the start time
    start_time = time.time()

    scaler = torch.amp.GradScaler() # Change from amp.GradScaler() to torch.cuda.amp.GradScaler("cuda") if using PyTorch 1.6 or later

    for epoch in range(num_epochs):
        net.train()
        train_loss = 0
        correct = 0
        total = 0
        loop = tqdm(train_loader, total=len(train_loader), dynamic_ncols=True)
        for images, labels in loop:
            images = images.to(device)
            labels = labels.to(device)
            #Clear the gradients
            optimizer.zero_grad()
            
            # Forward pass with mixed precision
            with torch.amp.autocast("cuda"):   # Change from amp.autocast() to torch.cuda.amp.autocast("cuda") if using PyTorch 1.6 or later
                outputs = net(images) 

                loss = loss_fn(outputs, labels)
            # loss.backward()
            scaler.scale(loss).backward() # Scale the loss and perform backpropagation
            scaler.step(optimizer) # Perform the optimizer step
            scaler.update() # Update the GradScaler

            train_loss += loss.item() # Accumulate the loss
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0) # Accumulate the number of images
            correct += (predicted == labels).sum().item() # Accumulate the number of correct predictions
            train_accuracy = 100 * correct / total
            loop.set_description(f'Training [{epoch + 1}/{num_epochs}]')
            loop.set_postfix(loss=train_loss / total, accuracy=train_accuracy)

        scheduler.step()
        train_loss /= len(train_loader)
        train_loss_values.append(train_loss)
        train_acc_values.append(train_accuracy)

        # Initialize val_accuracy and val_loss with defautl values
        val_accuracy = 0.0
        val_loss = 0.0

        # Validate the model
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
                    with torch.amp.autocast("cuda"):   # enable mixed precision training
                        outputs = net(images) 
                        loss = loss_fn(outputs, labels) 
                    val_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
                    all_probs.extend(torch.softmax(outputs, dim=1)[:, 1].detach().cpu().tolist()) 
                    all_labels.extend(labels.detach().cpu().tolist())
                    all_preds.extend(predicted.detach().cpu().tolist())
                    val_accuracy = 100 * correct / total
                    loop.set_description(f'Val [{epoch + 1}/{num_epochs}]')
                    loop.set_postfix(loss=val_loss / total, accuracy=val_accuracy)

                # Save the loss and accuracy values
                val_loss /= len(val_loader)
                val_loss_values.append(val_loss)
                val_acc_values.append(val_accuracy)
                val_epochs.append(epoch + 1)  # Record the epoch number where validation was performed




            # Save the best model
            if val_accuracy > best_acc:
                best_acc = val_accuracy
                torch.save({"state_dict": net.state_dict(),
                            "dataset": "mammogram_dataset",
                            "model_type": model_type,
                            "num_classes": 2,
                }, os.path.join('./checkpoints', f'{model_type}.pth'))
            

        # Early stopping
        if val_accuracy >= target_accuracy:
            print(f'Target accuracy of {target_accuracy}% reached at epoch {epoch + 1}') # Print the epoch number
            break

    # Record the end time
    end_time = time.time()
    print(f'Training time: {end_time - start_time:.2f}s')
    
    # Plot the loss and accuracy values
    plot_loss_accuracy(train_loss_values, val_loss_values, train_acc_values, val_acc_values, val_epochs, model_type)

    # Plot the confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot()
    plt.show()

    # Classification report
    print("Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=['Benign', 'Malignant']))

    print(type(net))
    print(net)
    print("Raw param count:", sum(p.numel() for p in net.parameters()) / 1e6, "M")
    

    # Call the function to compute efficiency metrics
    compute_efficiency_metrics(net, device)

    # F1 Score, Precision, Recall, Sensitivity, Specificity
    f1 = f1_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds)
    recall = recall_score(all_labels, all_preds)
    specificity = recall_score(all_labels, all_preds, pos_label=0)  # Specificity is the recall for the negative class
    print(f'F1 Score: {f1:.4f}')
    print(f'Precision: {precision:.4f}')
    print(f'Recall: {recall:.4f}')
    print(f'Specificity: {specificity:.4f}')

    # Plot ROC Curve and calculate AUC
    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    roc_auc = roc_auc_score(all_labels, all_probs)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='blue', label=f'ROC curve (area = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='red', linestyle='--')  
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend(loc='lower right')
    plt.show()

    print(f'ROC AUC Score: {roc_auc:.4f}')

    # Plot Precision-Recall Curve and calculate AUC
    precision, recall, _ = precision_recall_curve(all_labels, all_probs)
    pr_auc = auc(recall, precision)
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='blue', label=f'Precision-Recall curve (area = {pr_auc:.4f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc='lower left')
    plt.show()

    print(f'Precision-Recall AUC Score: {pr_auc:.4f}')

def plot_loss_accuracy(train_loss_values, val_loss_values, train_acc_values, val_acc_values, val_epochs, model_type):
    epochs = range(1, len(train_loss_values) + 1)

    plt.figure(figsize=(12, 4))
    
    # Plot loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_loss_values, 'bo-', label='Training loss')
    plt.plot(val_epochs, val_loss_values, 'ro-', label='Validation loss')
    plt.title(f'{model_type} Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    # Plot accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_acc_values, 'bo-', label='Training accuracy')
    plt.plot(val_epochs, val_acc_values, 'ro-', label='Validation accuracy')
    plt.title(f'{model_type} Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.show()



# Call the main function
if __name__ == '__main__':
    main(55, 256, 'Adam', 0.005, 'StepLR', 'efficientnet', target_accuracy=99) # Change the batch size from 256 to 128 beacause of GPU memory usage. Also change from 256 to 64
