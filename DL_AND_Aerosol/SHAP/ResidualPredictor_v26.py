import torch
import torch.nn as nn
import torch.optim as optim
import math
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import LambdaLR

# ============ 基础组件 ============ #

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, Q, K, V, mask=None, return_attn=False):
        B, Lq, _ = Q.shape
        _, Lk, _ = K.shape

        def split(x):
            Bx, Lx, _ = x.shape
            return x.view(Bx, Lx, self.num_heads, self.d_k).transpose(1, 2)

        Q, K, V = split(self.W_q(Q)), split(self.W_k(K)), split(self.W_v(V))
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask.unsqueeze(1).unsqueeze(2) == 0, -1e9)
        attn_probs = torch.softmax(attn_scores, dim=-1)
        out = torch.matmul(attn_probs, V)
        out = out.transpose(1, 2).contiguous().view(B, Lq, -1)
        out = self.W_o(out)
        if return_attn:
            return out, attn_probs
        return out


class PositionWiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_ff, d_model)
        )
    def forward(self, x):
        return self.net(x)


# ============ 动态特征融合模块 ============ #

class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()
        self.pg = MultiHeadAttention(d_model, nhead)  # profile -> global
        self.gp = MultiHeadAttention(d_model, nhead)  # global -> profile
        self.norm_p = nn.LayerNorm(d_model)
        self.norm_g = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, profile_tokens, global_tokens, mask=None, return_map=False):
        if return_map:
            p2g_out, p2g_attn = self.pg(profile_tokens, global_tokens, global_tokens, mask=None, return_attn=True)
        else:
            p2g_out = self.pg(profile_tokens, global_tokens, global_tokens, mask=None)
            p2g_attn = None
        
        profile_tokens = self.norm_p(profile_tokens + self.dropout(p2g_out))

        # 2. Global 关注 Profile
        g2p = self.gp(global_tokens, profile_tokens, profile_tokens, mask)
        global_tokens = self.norm_g(global_tokens + self.dropout(g2p))

        if return_map:
            return profile_tokens, global_tokens, p2g_attn
        return profile_tokens, global_tokens

class GatedFeatureFusion(nn.Module):
    """
    动态门控特征融合，用于替代简单的相加操作。
    学习每种特征（高度、空间、时间、剖面）的权重。
    """
    def __init__(self, d_model, num_features=4):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(d_model * num_features, d_model),
            nn.GELU(),
            nn.Linear(d_model, num_features),
            nn.Softmax(dim=-1)
        )

    def forward(self, features):
        """
        features: list of feature tensors [(B,L,d_model), ...]
        """
        B, L, D = features[0].shape
        concat = torch.cat(features, dim=-1)  # (B,L,d_model*num_features)
        weights = self.gate(concat).unsqueeze(-1)  # (B,L,num_features,1)
        feat_stack = torch.stack(features, dim=2)  # (B,L,num_features,d_model)
        fused = (weights * feat_stack).sum(dim=2)
        return fused, weights

# ============ 剖面嵌入模块 ============ #

class ProfileEmbedding(nn.Module):
    def __init__(self, F_profile, num_layers, d_model, use_height=True):
        super().__init__()
        self.d_model = d_model
        self.use_height = use_height

        self.profile_proj = nn.Linear(F_profile, d_model)
        self.height_emb = nn.Embedding(num_layers, d_model // 2)
        self.height_proj = nn.Linear(1, d_model // 2) if use_height else None
        self.height_merge = nn.Linear(d_model, d_model)

        self.latlon_proj = nn.Linear(4, d_model)
        self.day_emb = nn.Embedding(2, d_model // 2)
        self.month_proj = nn.Linear(2, d_model // 2)

        self.fusion = GatedFeatureFusion(d_model, num_features=4)

        # 新增：为每个特征加一个 LayerNorm
        self.norm_prof = nn.LayerNorm(d_model)
        self.norm_h = nn.LayerNorm(d_model)
        self.norm_space = nn.LayerNorm(d_model)
        self.norm_time = nn.LayerNorm(d_model)

    def sincos_encode(self, value, period, normalize_range):
        minv, maxv = normalize_range
        normed = torch.clamp((value - minv) / (maxv - minv), 0, 1) * period
        sin_enc = torch.sin(2 * math.pi * normed / period)
        cos_enc = torch.cos(2 * math.pi * normed / period)
        return torch.cat([sin_enc, cos_enc], dim=-1)

    def forward(self, x_profile, height_value, height_id, lat, lon, daynight, month):
        B, L, _ = x_profile.shape
        prof_emb = self.profile_proj(x_profile)

        # --- (2) 高度编码 ---
        h_emb = self.height_emb(height_id)

        # 如果出现多余维度，例如 [1, B, L, D] 或 [B, 1, L, D]，进行压缩
        while h_emb.dim() > 3:
            h_emb = h_emb.squeeze(0)

        # 现在 h_emb 期望形状: [L, D]
        if h_emb.dim() == 2:
            h_emb = h_emb.unsqueeze(0).expand(B, -1, -1)  # → [B, L, D]
        elif h_emb.dim() == 3 and h_emb.shape[0] != B:
            h_emb = h_emb.expand(B, -1, -1)
        elif h_emb.dim() == 3 and h_emb.shape[0] == B:
            pass
        else:
            raise ValueError(f"Unexpected height_emb shape: {h_emb.shape}")

        if self.use_height:
            hval_emb = self.height_proj(height_value)  # [B, L, D/2]
            # 若 h_emb 为 [B, L, D/2] 则拼接
            if hval_emb.shape[1] != h_emb.shape[1]:
                raise ValueError(f"height_value shape mismatch: {hval_emb.shape} vs {h_emb.shape}")
            h_emb = torch.cat([h_emb, hval_emb], dim=-1)  # [B, L, D]
        else:
            h_emb = torch.cat([h_emb, torch.zeros_like(h_emb)], dim=-1)

        h_emb = self.height_merge(h_emb)

        # 经纬度编码
        lat_enc = self.sincos_encode(lat, 180, [-90, 90])
        lon_enc = self.sincos_encode(lon, 360, [-180, 180])
        latlon_emb = self.latlon_proj(torch.cat([lat_enc, lon_enc], dim=-1)).unsqueeze(1).expand(B, L, -1)

        # --- (4) 时间编码 --- #
        # 确保 day_emb, month_emb 都是 [B, D/2]
        day_emb = self.day_emb(daynight)                     # [B, d_model//2]
        if day_emb.dim() > 2:
            day_emb = day_emb.squeeze(1)

        month_enc = self.sincos_encode(month.unsqueeze(-1), 12, [1, 12])  # [B, 2]
        month_emb = self.month_proj(month_enc)                # [B, d_model//2]
        if month_emb.dim() > 2:
            month_emb = month_emb.squeeze(1)

        # 拼接后 [B, D]
        time_emb = torch.cat([day_emb, month_emb], dim=-1)

        # 扩展到所有垂直层
        time_emb = time_emb.unsqueeze(1).expand(B, L, -1)    # [B, L, D]

        # 🔥 关键修改：在融合前归一化
        prof_emb = self.norm_prof(prof_emb)
        h_emb = self.norm_h(h_emb)
        latlon_emb = self.norm_space(latlon_emb)
        time_emb = self.norm_time(time_emb)
        # 动态融合
        fused_emb, weights = self.fusion([prof_emb, h_emb, latlon_emb, time_emb])
        return fused_emb, weights


# ============ 全局嵌入与注意力 ============ #

class GlobalEmbedding(nn.Module):
    def __init__(self, F_global, d_model):
        super().__init__()
        self.F_global = F_global
        self.d_model = d_model

        # 1. 核心修改：使用可学习的参数替代 nn.Linear
        # 这是一个形状为 [F_global, d_model] 的矩阵
        # 每一行对应一个全局变量的专属投影向量
        # 相当于为 48 个变量创建了 48 个独立的 Linear(1, d_model)
        self.feature_weights = nn.Parameter(torch.randn(F_global, d_model) * 0.02)
        self.feature_bias = nn.Parameter(torch.zeros(F_global, d_model))

        # 2. 变量身份编码 (Variable Identity Embedding)
        # 类似于 Transformer 的 Positional Embedding，这里表示变量的"ID"
        # 帮助模型区分即使数值相同，但物理意义不同的变量
        self.var_id_emb = nn.Parameter(torch.randn(F_global, d_model) * 0.02)
        
        # 3. 归一化层 (至关重要)
        # 因为输入数据没有标准化，投影后的数值范围可能波动很大
        # LayerNorm 可以把它们拉回到统一的分布，利于 Transformer 训练
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x_global):
        """
        Args:
            x_global: [Batch, F_global]  (未标准化的原始数据)
        Returns:
            embedding: [Batch, F_global, d_model]
        """
        B, F = x_global.shape
        
        # 扩展输入维度以便广播: [Batch, F, 1]
        x = x_global.unsqueeze(-1)
        
        # 线性变换: embedding[b, f, :] = x[b, f] * weight[f, :] + bias[f, :]
        # x: [B, F, 1]
        # weights: [F, D] -> unsqueeze -> [1, F, D]
        # 利用广播机制实现逐变量的独立投影
        
        # 公式含义：每个变量的值 x_i 乘以它专属的方向向量 w_i
        # 如果 x_i 很大（如1000），模型会学到很小的 w_i；反之亦然。
        weighted_feat = x * self.feature_weights.unsqueeze(0) + self.feature_bias.unsqueeze(0)
        
        # 加上变量身份编码
        out = weighted_feat + self.var_id_emb.unsqueeze(0)
        
        # 最后的归一化
        return self.norm(out)


class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()
        self.pg = MultiHeadAttention(d_model, nhead)  # profile -> global
        self.gp = MultiHeadAttention(d_model, nhead)  # global -> profile
        self.norm_p = nn.LayerNorm(d_model)
        self.norm_g = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, profile_tokens, global_tokens, mask=None, return_map=False):
        if return_map:
            p2g_out, p2g_attn = self.pg(profile_tokens, global_tokens, global_tokens, mask=None, return_attn=True)
        else:
            p2g_out = self.pg(profile_tokens, global_tokens, global_tokens, mask=None)
            p2g_attn = None
        
        profile_tokens = self.norm_p(profile_tokens + self.dropout(p2g_out))

        # 2. Global 关注 Profile
        g2p = self.gp(global_tokens, profile_tokens, profile_tokens, mask)
        global_tokens = self.norm_g(global_tokens + self.dropout(g2p))

        if return_map:
            return profile_tokens, global_tokens, p2g_attn
        return profile_tokens, global_tokens


# ============ Transformer 编码器 ============ #

class TransformerEncoder(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, num_layers):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "attn": MultiHeadAttention(d_model, num_heads),
                "ff": PositionWiseFeedForward(d_model, d_ff),
                "norm": nn.LayerNorm(d_model)
            })
            for _ in range(num_layers)
        ])

    def forward(self, x, mask=None):
        for layer in self.layers:
            x = x + layer["attn"](layer["norm"](x), layer["norm"](x), layer["norm"](x), mask)
            x = layer["norm"](x + layer["ff"](x))
        return x


# ============ 总模型 ============ #

class ResidualPredictor_v2(nn.Module):
    def __init__(self, F_profile, F_global, num_layers,
                 d_model=128, num_heads=8, d_ff=512, enc_layers=4,dropout=0.2):
        super().__init__()
        self.profile_emb = ProfileEmbedding(F_profile, num_layers, d_model)
        self.global_emb = GlobalEmbedding(F_global, d_model)
        self.encoder = TransformerEncoder(d_model, num_heads, d_ff, enc_layers)
        self.cross = CrossAttentionBlock(d_model, num_heads)
        self.out_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model//2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model//2, d_model//4),
            nn.GELU(), 
            nn.Dropout(dropout),
            nn.Linear(d_model//4, 1)
        )

        # 添加可学习的输出缩放和偏置
        self.output_scale = nn.Parameter(torch.tensor(1.0))
        self.output_bias = nn.Parameter(torch.tensor(0.0))

        # 添加更好的初始化
        self._init_weights()

        # 添加输入特征投影，用于残差连接
        self.input_proj = nn.Linear(F_profile, d_model)

    def _init_weights(self):
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                if 'out_proj' in name:
                    # 输出层使用较小的初始化
                    nn.init.normal_(module.weight, mean=0.0, std=0.02)
                    if module.bias is not None:
                        nn.init.constant_(module.bias, 0.0)
                else:
                    # 其他层使用Xavier初始化
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.constant_(module.bias, 0.0)
            elif isinstance(module, nn.LayerNorm):
                nn.init.constant_(module.weight, 1.0)
                nn.init.constant_(module.bias, 0.0)

    def forward(self, x_profile, x_global,
                height_value, height_id, lat, lon, daynight, month, mask=None, return_map=False):
        # 保存输入特征用于残差连接
        input_features = self.input_proj(x_profile)  

        prof_tokens, fusion_weights = self.profile_emb(x_profile, height_value, height_id, lat, lon, daynight, month)
        global_tokens = self.global_emb(x_global)
        enc_out = self.encoder(prof_tokens, mask)
        if return_map:
            fused_p, fused_g, p2g_attn  = self.cross(enc_out, global_tokens, mask, return_map)
        else:
            fused_p, fused_g  = self.cross(enc_out, global_tokens, mask, return_map)

        # 添加残差连接：输入特征 + 变换特征
        residual_out = input_features + fused_p

        pred = self.out_proj(residual_out).squeeze(-1)

        # 应用可学习的缩放和偏置
        pred = pred * self.output_scale + self.output_bias

        if return_map:
            return pred, fusion_weights, p2g_attn
        return pred, fusion_weights


# ============ 损失与训练辅助 ============ #

def magnitude_weighted_loss(pred, target, mask, power=1.0):
    """
    参数:
    power: 权重放大的幂次。
           power=0 -> 标准 MSE
           power=1 -> 权重与残差绝对值成正比 (关注大残差)
           power=2 -> 极度关注大残差
    """
    pred = torch.nan_to_num(pred, nan=0.0, posinf=1e4, neginf=-1e4)
    target = torch.nan_to_num(target, nan=0.0, posinf=1e4, neginf=-1e4)
    mask = mask.to(dtype=pred.dtype)
    # 1. 计算基础 MSE
    mse = (pred - target) ** 2
    
    # 原始权重：关注 Target 大的地方
    target_weight = torch.abs(target) ** power
    
    # 新增：虚警惩罚。
    # 如果 Target 很小 (接近0)，但 Pred 很大，我们希望 Weight 稍微大一点，
    # 迫使模型在 Target=0 时闭嘴。
    # exp(-|target|) 在 target=0 时为 1，在 target 大时衰减为 0
    false_alarm_penalty = torch.exp(-torch.abs(target) * 10.0) * 0.1 
    
    # 组合权重
    final_weight = target_weight + false_alarm_penalty + 0.1
    
    weighted_loss = mse * final_weight * mask
    return weighted_loss.sum() / (mask.sum() + 1e-8)

def get_scheduler(optimizer, warmup_steps=400, total_steps=80000):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))
    return LambdaLR(optimizer, lr_lambda)