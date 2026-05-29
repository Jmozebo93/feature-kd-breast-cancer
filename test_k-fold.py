import numpy as np
from sklearn.metrics import classification_report
import torch
from collections import OrderedDict
import torch.nn as nn
from tqdm import tqdm
from modules import data_loader
import torch
import glob
import os
from collections import OrderedDict
from modules.data_loader import TestLoader, BCDDataset, transformation
from models import BCDNet
from models.MobileNet_v3_small import MobileNetV3Small  # Import MobileNetV3Small
from efficientnet_pytorch import EfficientNet  # Import EfficientNet
from models.efficientNet import EfficientNetB0  # Import the custom EfficientNetB0 model
from torchvision.models import shufflenet_v2_x1_0, ShuffleNet_V2_X1_0_Weights
from sklearn.metrics import confusion_matrix, classification_report

# Fix random seeds for reproducibility
SEED = 123
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
np.random.seed(SEED)

# Prepare the device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def test(batch_size, model_type):
    # Create the model
    if model_type == 'BCDNet':
        net = BCDNet.model
    elif model_type == 'mobilenet_v3_small':
        net = MobileNetV3Small(num_classes=2)  
    elif model_type == 'efficientnet':
        net = EfficientNet.from_pretrained('efficientnet-b0', num_classes=2)
        #net = EfficientNetB0(num_classes=2)  
    elif model_type == 'shufflenet':
        net = shufflenet_v2_x1_0(weights=ShuffleNet_V2_X1_0_Weights.DEFAULT)
        net.fc = torch.nn.Linear(net.fc.in_features, 2)


    
    if torch.cuda.device_count() > 1:
        net = torch.nn.DataParallel(net)

    net.to(device)

    # Load the model from the checkpoint

    ckpt_dir = 'checkpoints'
    patterns = [
        os.path.join(ckpt_dir, f'{model_type}_best*.pth'),
        os.path.join(ckpt_dir, f'{model_type}*best*.pth'),
        os.path.join(ckpt_dir, f'{model_type}.pth'),
        os.path.join(ckpt_dir, f'{model_type}*.pth'),
    ]
    ckpt_path = None
    for p in patterns:
        matches = glob.glob(p)
        if matches:
            print(f'Pattern "{p}" matched: {matches}')
            ckpt_path = max(matches, key=os.path.getmtime)
            break
    if ckpt_path is None:
        print('Files in checkpoints:', os.listdir(ckpt_dir))
        raise FileNotFoundError(f'No checkpoint found for model_type={model_type} in {ckpt_dir}')

    # load checkpoint once
    checkpoint = torch.load(ckpt_path, map_location='cpu')
    print('Loaded checkpoint:', ckpt_path)
    print(list(checkpoint.keys())[:10])
    

    # Dynamically adjust keys in the state_dict
    new_state_dict = OrderedDict()
    for key, value in checkpoint.items():
        if not key.startswith("module.") and isinstance(net, torch.nn.DataParallel):  # Change to model and remove not  when testing mobileNet_v3_small
            # Replace "model." with "module." for DataParallel models
            new_key = "module." + key
        elif key.startswith("module.") and not isinstance(net, torch.nn.DataParallel):
            # Remove "module." prefix for non-DataParallel models
            new_key = key[len("module."):]

        else:
            # keep the way key as is
            new_key = key
        new_state_dict[new_key] = value

    # Load the new state dict into the model
    net.load_state_dict(new_state_dict)
    

    # Create the loss function
    loss = torch.nn.CrossEntropyLoss()

    # Create the test_set
    dataset = BCDDataset('./data', transformation)
    _, _, test_set = data_loader.split(dataset)

    # Create the TestLoader
    test_loader = TestLoader(test_set, batch_size=batch_size, shuffle=True)


    # Test the model
    net.eval()
    correct = 0
    total = 0
    all_preds = [] 
    all_labels = [] 
    with torch.no_grad():
        loop = tqdm(test_loader, total=len(test_loader))
        for images, labels in loop:
            images = images.to(device)
            labels = labels.to(device)
            outputs = net(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            # collect all predictions and labels
            all_preds.extend(predicted.cpu().tolist()) 
            all_labels.extend(labels.cpu().tolist()) 
            accuracy = 100 * correct / total
            loop.set_description(f'Accuracy: {accuracy:.2f}%')

    # print classification report
    print('\nFinal classification report on the test set:')
    print(classification_report(all_labels, all_preds, target_names=['Benign', 'Malignant']))
    print('Confusion Matrix:')
    print(confusion_matrix(all_labels, all_preds))


if __name__ == '__main__':
   test(batch_size=256, model_type='BCDNet')
   #test(batch_size=256, model_type='efficientnet')
   #test(batch_size=256, model_type='shufflenet')
   #test(batch_size=256, model_type='mobilenet_v3_small')
    