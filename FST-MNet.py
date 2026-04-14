import torch
import torch.nn as nn
import torch.nn.functional as F

class GATLayer(nn.Module):
    """Standard Graph Attention Layer."""
    def __init__(self, in_features, out_features, alpha=0.2):
        super(GATLayer, self).__init__()
        self.W = nn.Linear(in_features, out_features, bias=False)
        self.a = nn.Parameter(torch.empty(size=(2 * out_features, 1)))
        self.leakyrelu = nn.LeakyReLU(alpha)
        nn.init.xavier_uniform_(self.W.weight.data, gain=1.414)
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

    def forward(self, h, adj):
        # h: (B, N, F), adj: (N, N)
        Wh = self.W(h) # (B, N, out_features)
        
        # Prepare for attention calculation
        B, N, _ = Wh.size()
        a_input = torch.cat([Wh.repeat(1, 1, N).view(B, N * N, -1), Wh.repeat(1, N, 1)], dim=2).view(B, N, N, -1)
        e = self.leakyrelu(torch.matmul(a_input, self.a).squeeze(3)) # (B, N, N)

        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(adj > 0, e, zero_vec)
        attention = F.softmax(attention, dim=2)
        
        h_prime = torch.bmm(attention, Wh) # (B, N, out_features)
        return F.elu(h_prime)

class MGAT(nn.Module):
    """Multi-Graph Attention Network (MGAT) for Spatial-Temporal Features."""
    def __init__(self, in_channels, hidden_channels, num_graphs=2):
        super(MGAT, self).__init__()
        self.num_graphs = num_graphs
        # We assume multiple graphs (e.g., distance graph, passenger flow graph)
        self.gat_layers = nn.ModuleList([
            GATLayer(in_channels, hidden_channels) for _ in range(num_graphs)
        ])
        # Weighting for different graphs
        self.graph_weights = nn.Parameter(torch.ones(num_graphs) / num_graphs)

    def forward(self, x, adjs):
        # x: (B, T, N, F) -> flatten time for spatial attention
        B, T, N, F_in = x.size()
        x_reshaped = x.view(B * T, N, F_in)
        
        out = 0
        weights = F.softmax(self.graph_weights, dim=0)
        
        for i in range(self.num_graphs):
            gat_out = self.gat_layers[i](x_reshaped, adjs[i])
            out += weights[i] * gat_out
            
        return out.view(B, T, N, -1)

class MSFCN(nn.Module):
    """Multi-Scale Frequency Convolutional Network (MSFCN)."""
    def __init__(self, in_channels, hidden_channels, seq_len):
        super(MSFCN, self).__init__()
        self.seq_len = seq_len
        # The number of frequency bins returned by rfft
        self.freq_len = seq_len // 2 + 1 
        
        # Multi-scale 1D convolutions applied to the frequency domain magnitude
        self.conv1 = nn.Conv1d(in_channels, hidden_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(in_channels, hidden_channels, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(in_channels, hidden_channels, kernel_size=7, padding=3)
        
        self.freq_fusion = nn.Linear(hidden_channels * 3, hidden_channels)

    def forward(self, x):
        # x: (B, T, N, F)
        B, T, N, F_in = x.size()
        
        # Fast Fourier Transform along the temporal dimension (T)
        # Using rfft for real-valued inputs
        x_freq = torch.fft.rfft(x, dim=1) # (B, Freq, N, F_in)
        
        # Extract magnitude to process with standard convolutions
        x_mag = torch.abs(x_freq) 
        
        # Reshape for 1D convolution: Treat time/freq as the spatial dimension of conv1d
        x_mag = x_mag.permute(0, 2, 3, 1).reshape(B * N, F_in, self.freq_len)
        
        # Multi-scale feature extraction
        out1 = F.relu(self.conv1(x_mag))
        out2 = F.relu(self.conv2(x_mag))
        out3 = F.relu(self.conv3(x_mag))
        
        # Concatenate multi-scale features
        out = torch.cat([out1, out2, out3], dim=1) # (B*N, hidden*3, freq_len)
        
        # Global pooling over the frequency dimension and fusion
        out = out.mean(dim=2) # (B*N, hidden*3)
        out = self.freq_fusion(out) # (B*N, hidden)
        
        return out.view(B, N, -1)

class MinRedundancyFusion(nn.Module):
    """Minimum-Redundancy-Based Feature Fusion Module."""
    def __init__(self, st_channels, freq_channels, out_channels):
        super(MinRedundancyFusion, self).__init__()
        # Gate mechanism to minimize redundancy between spatial-temporal and frequency features
        self.gate = nn.Sequential(
            nn.Linear(st_channels + freq_channels, st_channels + freq_channels),
            nn.Sigmoid()
        )
        self.fusion = nn.Linear(st_channels + freq_channels, out_channels)

    def forward(self, st_feat, freq_feat):
        # st_feat: (B, T, N, C_st), freq_feat: (B, N, C_freq)
        # Pool st_feat temporally to match freq_feat for fusion
        st_pooled = st_feat.mean(dim=1) # (B, N, C_st)
        
        # Concatenate
        combined = torch.cat([st_pooled, freq_feat], dim=-1) # (B, N, C_st + C_freq)
        
        # Gating to suppress redundant features
        gating_weights = self.gate(combined)
        refined_features = combined * gating_weights
        
        # Final fusion
        fused = F.relu(self.fusion(refined_features)) # (B, N, out_channels)
        return fused

class STConvBlock(nn.Module):
    """Spatial-Temporal Convolutional Block."""
    def __init__(self, in_channels, hidden_channels):
        super(STConvBlock, self).__init__()
        # Temporal Conv (1D over time)
        self.t_conv = nn.Conv1d(in_channels, hidden_channels, kernel_size=3, padding=1)
        # Spatial Transform (Simplified as a linear projection here, 
        # normally uses graph conv, but features are already spatially enriched by MGAT)
        self.s_conv = nn.Linear(hidden_channels, hidden_channels)
        self.norm = nn.LayerNorm(hidden_channels)

    def forward(self, x):
        # x: (B, N, T, C)
        B, N, T, C = x.size()
        x = x.view(B * N, C, T)
        
        # Temporal Conv
        t_out = F.relu(self.t_conv(x))
        t_out = t_out.view(B, N, T, -1).permute(0, 2, 1, 3) # (B, T, N, hidden)
        
        # Spatial Conv (applied to each timestep)
        out = F.relu(self.s_conv(t_out)) # (B, T, N, hidden)
        
        # Residual + Norm
        # Permute back to match norm expecting (..., hidden)
        out = self.norm(out + x.view(B, N, T, C).permute(0, 2, 1, 3)) 
        return out

class MultiStepForecastingModule(nn.Module):
    """Multi-Step Forecasting Module with Confidence-Gated Recursive Error Suppression."""
    def __init__(self, in_channels, hidden_channels, out_dim, out_steps):
        super(MultiStepForecastingModule, self).__init__()
        self.out_steps = out_steps
        self.hidden_channels = hidden_channels
        
        self.st_blocks = nn.ModuleList([
            STConvBlock(in_channels if i==0 else hidden_channels, hidden_channels)
            for i in range(2)
        ])
        
        # Autoregressive cell for multi-step prediction
        self.rnn_cell = nn.GRUCell(in_channels, hidden_channels)
        
        # Confidence Gate for Error Suppression
        # Predicts how confident the model is in the current step to suppress error propagation
        self.confidence_gate = nn.Sequential(
            nn.Linear(hidden_channels, 1),
            nn.Sigmoid()
        )
        
        self.output_proj = nn.Linear(hidden_channels, out_dim)

    def forward(self, fused_feat, seq_len):
        # fused_feat (Initial Hidden State context): (B, N, C)
        B, N, C = fused_feat.size()
        
        predictions = []
        
        # Initialize hidden state
        hx = fused_feat.view(B * N, C)
        
        # Context input for the first step
        current_input = torch.zeros(B * N, C, device=fused_feat.device)

        for step in range(self.out_steps):
            # 1. Recursive update
            hx = self.rnn_cell(current_input, hx)
            
            # 2. Confidence-Gated Error Suppression
            confidence = self.confidence_gate(hx) # (B*N, 1) \in [0, 1]
            
            # Suppress potential cumulative errors based on confidence
            # If confidence is low, the hidden state's magnitude is decayed to prevent wild drift
            hx_suppressed = hx * confidence 
            
            # 3. Generate prediction for this step
            pred = self.output_proj(hx_suppressed) # (B*N, out_dim)
            predictions.append(pred.view(B, N, -1))
            
            # 4. Use prediction/hidden state as input for the next step 
            # (In a real scenario, pred is projected back to hidden dim)
            current_input = hx_suppressed
            
        # (B, out_steps, N, out_dim)
        return torch.stack(predictions, dim=1) 

class FSTMNet(nn.Module):
    """
    FST-MNet: Spatial-Temporal Multi-Step Forecasting Approach for 
    Urban Rail Transit Flood Risk via Frequency-Domain Feature Enhancement
    """
    def __init__(self, 
                 num_nodes, 
                 in_features, 
                 seq_len, 
                 out_steps, 
                 out_dim=1,
                 hidden_channels=64, 
                 num_graphs=2):
        super(FSTMNet, self).__init__()
        
        self.num_nodes = num_nodes
        self.seq_len = seq_len
        self.out_steps = out_steps
        
        # 1. Dual-stream feature extraction networks
        # Spatial-Temporal Stream (MGAT)
        self.mgat = MGAT(in_channels=in_features, 
                         hidden_channels=hidden_channels, 
                         num_graphs=num_graphs)
        
        # Frequency-Domain Stream (MSFCN)
        self.msfcn = MSFCN(in_channels=in_features, 
                           hidden_channels=hidden_channels, 
                           seq_len=seq_len)
        
        # 2. Minimum-Redundancy-Based Feature Fusion
        self.fusion = MinRedundancyFusion(st_channels=hidden_channels,
                                          freq_channels=hidden_channels,
                                          out_channels=hidden_channels)
        
        # 3. Confidence-Gated Multi-Step Forecasting Module
        self.forecaster = MultiStepForecastingModule(in_channels=hidden_channels,
                                                     hidden_channels=hidden_channels,
                                                     out_dim=out_dim,
                                                     out_steps=out_steps)

    def forward(self, x, adjs):
        """
        Args:
            x: Input feature tensor of shape (Batch, Seq_Len, Nodes, Features)
            adjs: List of Adjacency matrices, each of shape (Nodes, Nodes)
        Returns:
            predictions: Multi-step forecasts of shape (Batch, Out_Steps, Nodes, Out_Dim)
        """
        # Step 1: Explicitly extract dual-stream features
        st_features = self.mgat(x, adjs)      # Output: (B, T, N, Hidden)
        freq_features = self.msfcn(x)         # Output: (B, N, Hidden)
        
        # Step 2: Minimum-redundancy fusion
        fused_features = self.fusion(st_features, freq_features) # Output: (B, N, Hidden)
        
        # Step 3: Confidence-gated recursive forecasting
        # We pass the fused context to guide the autoregressive multi-step block
        predictions = self.forecaster(fused_features, self.seq_len)
        
        return predictions
