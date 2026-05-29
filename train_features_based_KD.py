import os
import profile
from ptflops import get_model_complexity_info
import time
import torch
import torch.nn as nn
from fvcore.nn import FlopCountAnalysis
from collections import OrderedDict
import torch.nn.functional as F
from torch import nn
from tqdm import tqdm
from efficientnet_pytorch import EfficientNet
from models.MobileNet_v3_small import MobileNetV3Small
from models.Custom_studentNN import CustomStudentNN
from modules.data_loader import BCDDataset, TestLoader, TrainLoader, ValLoader
from modules import data_loader
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report, f1_score, precision_score, recall_score, roc_curve, roc_auc_score
from sklearn.metrics import precision_recall_curve, average_precision_score
import matplotlib.pyplot as plt
import numpy as np
from thop import profile  # For FLOPs and params calculation


class DynamicFeatureProjector(nn.Module):
	"""
	Lazily creates a 1x1 conv to project student feature channels to match teacher.
	Initializes on first call based on incoming feature shapes.
	"""
	def __init__(self):
		super().__init__()
		self.proj = None

	def forward(self, student_feat: torch.Tensor, teacher_channels: int) -> torch.Tensor:
		if self.proj is None:
			in_ch = student_feat.shape[1]
			self.proj = nn.Conv2d(in_ch, teacher_channels, kernel_size=1, bias=False).to(
				device = student_feat.device,
				dtype = student_feat.dtype
			)
			# Kaiming init for conv
			nn.init.kaiming_normal_(self.proj.weight, nonlinearity='linear')
			#self.proj.to(student_feat.device)
		return self.proj(student_feat)


def extract_teacher_features(teacher, x: torch.Tensor) -> torch.Tensor:
	"""
	Get convolutional features from the teacher model.
	Supports EfficientNet (extract_features), torchvision MobileNetV3 via
	`model.features`, and modules exposing a `features` Sequential.
	"""
	# EfficientNet-style
	if hasattr(teacher, 'extract_features'):
		return teacher.extract_features(x)
	# Wrapper with inner `.model.features` (e.g., MobileNetV3Small)
	if hasattr(teacher, 'model') and hasattr(teacher.model, 'features'):
		return teacher.model.features(x)
	# Plain modules with `.features`
	if hasattr(teacher, 'features'):
		return teacher.features(x)
	raise AttributeError('Teacher does not expose feature extractor: expected `extract_features`, `.model.features`, or `.features`.')


def extract_student_features(student: CustomStudentNN, x: torch.Tensor) -> torch.Tensor:
	"""Return CustomStudentNN feature map from its backbone before pooling."""
	return student.features(x)
def feature_kd_loss(student_feat: torch.Tensor, teacher_feat: torch.Tensor, projector: DynamicFeatureProjector) -> torch.Tensor:
	"""
	Align spatial dims via bilinear interpolation, project channels via 1x1 conv,
	then compute MSE between l2-normalized features.
	"""
	# Align spatial size to teacher
	if student_feat.shape[-2:] != teacher_feat.shape[-2:]:
		student_feat = F.interpolate(student_feat, size=teacher_feat.shape[-2:], mode='bilinear', align_corners=False)

	# Project channels to match teacher
	student_feat = projector(student_feat, teacher_channels=teacher_feat.shape[1])

	# Normalize across spatial locations per channel for scale invariance
	N, C, H, W = teacher_feat.shape
	student_vec = student_feat.view(N, C, -1)
	teacher_vec = teacher_feat.view(N, C, -1)
	student_vec = F.normalize(student_vec, dim=2)
	teacher_vec = F.normalize(teacher_vec, dim=2)

	# MSE loss
	return F.mse_loss(student_vec, teacher_vec)



def logit_kd_loss(student_logits, teacher_logits, temperature=4.0):
    """
    Compute KL divergence between softened student and teacher logits.
    Softening is done by dividing logits by temperature before applying softmax.
    """
    teacher_probs = F.softmax(teacher_logits / temperature, dim=1)
    student_log_probs = F.log_softmax(student_logits / temperature, dim=1)
    return nn.KLDivLoss(reduction='batchmean')(student_log_probs, teacher_probs) * (temperature ** 2)

def plot_roc_curve(model, loader, device, title="ROC Curve"):
    model.eval()

    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)[:, 1]  # malignant prob

            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # Compute ROC
    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    auc_score = roc_auc_score(all_labels, all_probs)

    # Plot
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {auc_score:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()

    print(f"{title} AUC: {auc_score:.4f}")

    return auc_score

def plot_pr_curve(model, loader, device, title="PR Curve"):
    model.eval()

    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            probs = torch.softmax(logits, dim=1)[:, 1]  # malignant prob

            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # Compute PR curve
    precision, recall, _ = precision_recall_curve(all_labels, all_probs)
    ap_score = average_precision_score(all_labels, all_probs)

    # Plot
    plt.figure()
    plt.plot(recall, precision, label=f"AP = {ap_score:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()

    print(f"{title} Average Precision (AP): {ap_score:.4f}")

    return ap_score
# Remove leading 'module.' from DataParallel checkpoints
def _strip_module_prefix(state_dict):
    """Remove leading 'module.' from DataParallel checkpoints."""
    new_state = OrderedDict()
    for k, v in state_dict.items():
        if k.startswith("module."):
            new_state[k[len("module."):]] = v
        else:
            new_state[k] = v
    return new_state

# Auto-load teacher by checking metadata in checkpoint
def load_teacher_checkpoint(teacher, ckpt_path, expected_dataset, device):
    ckpt = torch.load(ckpt_path, map_location=device)

    # Support both formats:
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        # Optional dataset guard (only if you saved it)
        if "dataset" in ckpt and expected_dataset is not None:
            if ckpt["dataset"] != expected_dataset:
                raise ValueError(f"Teacher checkpoint dataset={ckpt['dataset']} "
                                 f"does not match expected={expected_dataset}.")
        state = ckpt["state_dict"]
    else:
        state = ckpt

    # Fix DataParallel prefixes
    state = _strip_module_prefix(state)

    # Load strictly so you know it matched
    teacher.load_state_dict(state, strict=True)

    teacher.to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    return teacher

def main(epochs: int = 55,
		 batch_size: int = 128,
		 lr: float = 0.001,
		 alpha_feat: float = 0.5,
		 alpha_logit: float = 0.1,
		 num_workers: int = 32,
		 save_path: str = './checkpoints/custom_student_features_kd.pth'):
	torch.cuda.empty_cache()
	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

	# Checkpoint paths
	dataset_name = "mammogram_dataset"
	ckpt_path = "./checkpoints/efficientnet.pth"  # Teacher checkpoint path

	# Data
	dataset = BCDDataset('./data', data_loader.transformation)
	train_set, val_set, _ = data_loader.split(dataset)
	train_loader = TrainLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
	val_loader = ValLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
	

	# Models
	teacher = EfficientNet.from_pretrained('efficientnet-b0', num_classes=2)
	#teacher = MobileNetV3Small(num_classes=2) # Uncomment to switch to MobileNetV3Small teacher, but make sure to update ckpt_path to the correct checkpoint for MobileNetV3Small
	student = CustomStudentNN(num_classes=2, width=0.5) # custom student
	teacher.to(device)
	with torch.no_grad():
		w0 = next(teacher.parameters())
		print("[Teacher Before load] mean:", w0.mean().item(), "std:", w0.std().item()) # Check 2: confirm weights are loaded
	teacher = load_teacher_checkpoint(teacher, ckpt_path, expected_dataset=dataset_name, device=device)
	print("Loaded teacher checkpoint from:", ckpt_path) # Check 1: confirm checkpoint loading

	# Check #3 
	#fresh_teacher = MobileNetV3Small(num_classes=2).to(device) # Uncomment if using MobileNetV3Small teacher
	fresh_teacher = EfficientNet.from_pretrained('efficientnet-b0', num_classes=2).to(device)
	fresh_teacher.eval()

	def param_norm(model):
		return torch.sqrt(sum((p.detach()**2).sum() for p in model.parameters())).item()

	def param_distance(m1, m2):
		return torch.sqrt(sum(((p1.detach() - p2.detach())**2).sum()
							for p1, p2 in zip(m1.parameters(), m2.parameters()))).item()

	print("[Check #3] Fresh teacher param L2 norm :", param_norm(fresh_teacher))
	print("[Check #3] Loaded teacher param L2 norm:", param_norm(teacher))
	print("[Check #3] L2 distance (fresh vs loaded):", param_distance(fresh_teacher, teacher))
	
	# Check loaded weights
	with torch.no_grad():
		w1 = next(teacher.parameters())
		print("[Teacher After load] mean:", w1.mean().item(), "std:", w1.std().item()) # Check 2: confirm weights are loaded

	student.to(device)
	if torch.cuda.device_count() > 1:
		student = nn.DataParallel(student)

	# Freeze teacher
	for p in teacher.parameters():
		p.requires_grad = False
	teacher.eval()

	# Optimization
	ce_loss = nn.CrossEntropyLoss()
	projector = DynamicFeatureProjector().to(device)
	# Include projector parameters with student
	optimizer = torch.optim.Adam(list(student.parameters()) + list(projector.parameters()), lr=lr)
	scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

	# Logs
	train_loss_values = []
	val_acc_values = []
	val_epochs = []
	start_time = time.time()

	for epoch in range(epochs):
		student.train()
		running_loss = 0.0
		running_agree = 0.0
		correct = 0
		total = 0
		loop = tqdm(train_loader, total=len(train_loader), dynamic_ncols=True)
		

		for images, labels in loop:
			images = images.to(device)
			labels = labels.to(device)

			with torch.no_grad():
				t_logits = teacher(images)
				t_feat = extract_teacher_features(teacher, images)

			# Student forward
			s_logits = student(images)

			# Handle DataParallel for feature extraction
			s_feat = extract_student_features(student.module if isinstance(student, nn.DataParallel) else student, images)
			#student_ref = student.module if isinstance(student, nn.DataParallel) else student
			# Losses
			loss_ce = ce_loss(s_logits, labels)
			loss_logit = logit_kd_loss(s_logits, t_logits, temperature=4.0) 
			loss_feat = feature_kd_loss(s_feat, t_feat, projector) #Replaced s_feat with s_vec and added student_model argument

			#loss = (1 - alpha_feat) * loss_ce + alpha_feat * loss_feat
			loss = (1 - alpha_feat - alpha_logit) * loss_ce + alpha_feat * loss_feat + alpha_logit * loss_logit

			if epoch == 0 and loop.n == 0:
				print("Teacher feature shape:", t_feat.shape)
				print("Student feature shape:", s_feat.shape)

			optimizer.zero_grad()
			loss.backward()
			optimizer.step()

			running_loss += loss.item()
			_, pred = torch.max(s_logits, 1)
			total += labels.size(0)
			correct += (pred == labels).sum().item()
			train_acc = 100.0 * correct / total
			loop.set_description(f'Training [{epoch + 1}/{epochs}]')
			loop.set_postfix(loss=running_loss / max(1, total), acc=train_acc)

		scheduler.step()
		avg_train_loss = running_loss / len(train_loader)
		train_loss_values.append(avg_train_loss)
		

		# Validation every 5 epochs
		if (epoch + 1) % 5 == 0:
			student.eval()
			val_correct = 0
			val_total = 0
			with torch.no_grad():
				for images, labels in val_loader:
					images = images.to(device)
					labels = labels.to(device)
					outputs = student(images)
					_, predicted = torch.max(outputs, 1)
					val_total += labels.size(0)
					val_correct += (predicted == labels).sum().item()
			val_acc = 100.0 * val_correct / val_total
			val_acc_values.append(val_acc)
			val_epochs.append(epoch + 1)
			print(f'Validation Accuracy: {val_acc:.2f}%')

	# Save
	torch.save(student.module.state_dict() if isinstance(student, nn.DataParallel) else student.state_dict(), save_path)

	# Final metrics on validation set
	all_labels = []
	all_preds = []
	student.eval()
	with torch.no_grad():
		for images, labels in val_loader:
			images = images.to(device)
			labels = labels.to(device)
			outputs = student(images)
			_, predicted = torch.max(outputs, 1)
			all_labels.extend(labels.cpu().numpy())
			all_preds.extend(predicted.cpu().numpy())

	cm = confusion_matrix(all_labels, all_preds)
	disp = ConfusionMatrixDisplay(confusion_matrix=cm)
	disp.plot()
	plt.title('Confusion Matrix (Val)')
	plt.show()

	# Classification Report
	print('Classification Report (Val):')
	print(classification_report(all_labels, all_preds, target_names=['Benign', 'Malignant']))
	f1 = f1_score(all_labels, all_preds)
	precision = precision_score(all_labels, all_preds)
	recall = recall_score(all_labels, all_preds)
	specificity = recall_score(all_labels, all_preds, pos_label=0)
	print(f'F1: {f1:.3f}  Precision: {precision:.3f}  Recall: {recall:.3f}  Specificity: {specificity:.3f}')

	print("\n================ Efficiency Metrics =================\n")

	model_for_eval = student.module if isinstance(student, nn.DataParallel) else student
	model_for_eval = model_for_eval.to(device)
	model_for_eval.eval()

	true_params = sum(p.numel() for p in model_for_eval.parameters())
	dummy = torch.randn(1, 3, 224, 224).to(device)

	flops_analyzer = FlopCountAnalysis(model_for_eval, dummy)
	flops = flops_analyzer.total()

	with torch.no_grad():
		for _ in range(20):
			_ = model_for_eval(dummy)

	if device.type == "cuda":
		torch.cuda.synchronize()

	start = time.time()
	with torch.no_grad():
		for _ in range(100):
			_ = model_for_eval(dummy)

	if device.type == "cuda":
		torch.cuda.synchronize()

	end = time.time()
	latency_ms = (end - start) / 100 * 1000

	print(f"Total Parameters: {true_params / 1e6:.4f} M")
	print(f"FLOPs: {flops / 1e9:.4f} GFLOPs")
	print(f"Inference Latency: {latency_ms:.3f} ms/image")
	print("\n=====================================================\n")

	# Making sure the student is fully back on the correct device before plotting
	student = student.to(device)
	if isinstance(student, nn.DataParallel):
		student.module.to(device)
	student.eval()

	first_param = next(student.parameters())
	print("[Before ROC] student device:", first_param.device)

	# ROC Curve on validation set
	print("\n=== ROC Curve on Validation Set ===")
	plot_roc_curve(student, val_loader, device, title="Student ROC Curve (Val)")

	# PR Curve on validation set
	print("\n=== Precision-Recall Curve on Validation Set ===")
	plot_pr_curve(student, val_loader, device, title="Student PR Curve (Val)")



	# Loss vs Validation Accuracy plot
	plt.figure()
	plt.plot(range(1, len(train_loss_values) + 1), train_loss_values, label='Train Loss')
	plt.plot(val_epochs, val_acc_values, label='Val Accuracy')
	plt.xlabel('Epochs')
	plt.ylabel('Loss/Accuracy')
	plt.title('Feature KD: Loss vs Val Accuracy')
	plt.legend()
	plt.show()


if __name__ == '__main__':
	main(epochs=100, batch_size=128, lr=0.0001, alpha_feat=0.7, alpha_logit=0.1, num_workers=32) 

