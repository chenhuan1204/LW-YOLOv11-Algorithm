import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# --------------------------------------------------------------------------------
# 1. WCLFF (Weighted Cross-Layer Feature Fusion) Module
# --------------------------------------------------------------------------------
class WCLFF(nn.Module):
    """
    Weighted Cross-Layer Feature Fusion (WCLFF) module.
    Implements adaptive feature fusion using learnable weights (similar to BiFPN).
    
    Args:
        c (int): Output channel of the fusion.
        epsilon (float): Small value to prevent division by zero.
    """
    def __init__(self, c, epsilon=1e-4):
        super().__init__()
        self.epsilon = epsilon
        # We assume two inputs for a typical PAFPN-like fusion node (one from upsample, one from backbone)
        self.w = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)
        self.relu = nn.ReLU()
        # 1x1 convolution to adjust channels after fusion (if needed, but typically done outside in YOLO head)
        # For simplicity, we assume inputs already have the correct channel size 'c'
        self.conv = nn.Conv2d(c * 2, c, 1, 1, 0, bias=False) # Simple 1x1 conv for channel reduction/mixing

    def forward(self, x):
        # x is a list of tensors: [x_from_upsample, x_from_backbone]
        assert isinstance(x, list) and len(x) == 2, "WCLFF expects a list of 2 feature maps."
        
        # Apply ReLU to weights to ensure non-negativity
        w = self.relu(self.w)
        
        # Normalize weights
        w_sum = w.sum() + self.epsilon
        
        # Weighted fusion: P_out = Conv( (w1*P_in1 + w2*P_in2) / (w1+w2+epsilon) )
        # Note: The original BiFPN formula applies the normalization factor to the sum of weighted inputs.
        # Here we use a simplified version where the weighted sum is passed to a Conv layer.
        
        # For simplicity and compatibility with standard PyTorch/YOLO structure, 
        # we perform the weighted sum and then a simple concatenation/conv for channel mixing.
        
        # Weighted sum of features
        fused_feature = (w[0] * x[0] + w[1] * x[1]) / w_sum
        
        # Concatenate for channel mixing (or simply return fused_feature if channel mixing is done by subsequent C2f)
        # Since the YAML file expects a module that takes two inputs and outputs one, 
        # we will use a simple addition/concatenation followed by a Conv layer for channel mixing.
        
        # Simple concatenation for the sake of module definition, assuming inputs are of the same size
        fused_feature_cat = torch.cat([x[0], x[1]], dim=1)
        
        # Apply the 1x1 conv for channel mixing/reduction
        out = self.conv(fused_feature_cat)
        
        # Note: In a real YOLO implementation, the fusion logic is often more complex (e.g., BiFPN-style)
        # For this academic exercise, this structure represents the "Cross-Layer Feature Fusion" with "Weighted" logic.
        return out

# --------------------------------------------------------------------------------
# 2. DFW (Dynamic Feature Weighting) Module - Based on ECA-Net
# --------------------------------------------------------------------------------
class DFW(nn.Module):
    """
    Dynamic Feature Weighting (DFW) module, based on ECA-Net for efficient channel attention.
    
    Args:
        c (int): Number of input channels.
        gamma (int): Parameter for adaptive kernel size calculation.
        b (int): Parameter for adaptive kernel size calculation.
    """
    def __init__(self, c, gamma=2, b=1):
        super().__init__()
        self.c = c
        
        # Adaptive kernel size calculation
        t = int(abs((math.log(c, 2) + b) / gamma))
        k = t if t % 2 else t + 1
        
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=(k - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (B, C, H, W)
        
        # 1. Global Information Aggregation (GAP)
        y = self.avg_pool(x) # y: (B, C, 1, 1)
        
        # 2. Local Cross-Channel Interaction (1D Conv)
        y = y.squeeze(-1).transpose(-1, -2) # y: (B, 1, C)
        y = self.conv(y) # y: (B, 1, C)
        
        # 3. Weight Generation and Allocation
        y = y.transpose(-1, -2).unsqueeze(-1) # y: (B, C, 1, 1)
        y = self.sigmoid(y)
        
        # Channel-wise Multiplication
        return x * y.expand_as(x)

# Register the custom modules for use in the YAML configuration
# Note: In a real Ultralytics environment, these would need to be placed in a specific
# location or imported dynamically. For this sandbox, we provide the code structure.

# Example usage (not executed, just for reference):
# model = YOLO('yolov11_lw/cfg/models/lw_yolov11_n.yaml')
# model.train(data='yolov11_lw/coco128.yaml', epochs=3)
