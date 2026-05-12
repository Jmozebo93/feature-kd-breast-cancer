import torch
import torch.nn as nn



class CustomStudentNN(nn.Module):
    def __init__(self, num_classes = 2, width = 1.0):
        super(CustomStudentNN, self).__init__()
        
        # Add a width parameter to scale the number of channels in each layer
        def c(ch):
            return max(8, int(ch*width))
        
        c1 = c(64)
        c2 = c(192)
        c3 = c(384)
        c4 = c(256)
        c5 = c(128)
        
        self.features = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size = 11, stride = 4, padding = 2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = 3, stride = 2),
            nn.Conv2d(c1, c2, kernel_size = 5, padding = 2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = 3, stride = 2),
            nn.Conv2d(c2, c3, kernel_size = 3, padding = 1),
            nn.ReLU(),
            nn.Conv2d(c3, c4, kernel_size = 3, padding = 1),
            nn.ReLU(),
            nn.Conv2d(c4, c5, kernel_size = 3, padding = 1),    #Changed from 256 to 128
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = 3, stride = 2)
            

        )

        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(),
            nn.Linear(c5 * 6 * 6, 64),  #Changed from 256 to 128
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )
        
        
        

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        
        return x
    
