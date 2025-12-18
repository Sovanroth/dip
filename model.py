# model.py
import torch # type: ignore
import torch.nn as nn # type: ignore

class DnCNN(nn.Module):
    def __init__(self, channels=1, num_of_layers=17): # Ensure this is 17 if main.py is 17
        super(DnCNN, self).__init__()
        features = 64
        # Initial Layer: bias=True by default
        layers = [nn.Conv2d(channels, features, 3, 1, 1), nn.ReLU(inplace=True)]
        
        # Intermediate Layers (Loop)
        for _ in range(num_of_layers - 2):
            layers += [
                # Change 1: REMOVE 'bias=False' here
                nn.Conv2d(features, features, 3, 1, 1), # <-- FIX 1: Allow bias
                
                # Change 2: Add 'affine=False'
                nn.BatchNorm2d(features, affine=False), # <-- FIX 2: Non-affine BatchNorm
                
                nn.ReLU(inplace=True)
            ]
        # Final Layer: bias=False is fine
        layers += [nn.Conv2d(features, channels, 3, 1, 1, bias=False)]
        self.dncnn = nn.Sequential(*layers)

    def forward(self, x):
        noise = self.dncnn(x)
        return x - noise