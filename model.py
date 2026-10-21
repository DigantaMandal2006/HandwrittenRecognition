import torch
from torch import nn

class DigitCNN(nn.Module):
    """Two convolution blocks followed by a ten-class classifier."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),nn.Linear(32*7*7,64),nn.ReLU(),nn.Dropout(.3),nn.Linear(64,10))
    def forward(self,x):
        return self.net(x)
