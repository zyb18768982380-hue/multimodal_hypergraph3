"""
断点续训脚本 - 从上次保存的 checkpoint 继续训练
使用方法:
1. 在 PyCharm 中运行此脚本
2. 脚本会自动找到最新的 checkpoint 并继续训练
3. 或者手动指定 checkpoint 路径
"""

import os, json, torch, numpy as np
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import pandas as pd
from torch.utils.data import TensorDataset, DataLoader
import logging
from tqdm import tqdm
import glob

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS_DIR = os.path.join(BASE_DIR, 'logs')
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

file_handler = logging.FileHandler(os.path.join(LOGS_DIR, 'train_resume.log'), encoding='utf-8')
file_handler.setLevel(logging.INFO)
file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))

stream_handler = logging.StreamHandler()
stream_handler.setLevel(logging.INFO)
stream_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))
stream_handler.stream.reconfigure(encoding='utf-8') if hasattr(stream_handler.stream, 'reconfigure') else None

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.addHandler(file_handler)
logger.addHandler(stream_handler)


class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=3.0, label_smoothing=0.05):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing
    
    def forward(self, inputs, targets):
        num_classes = inputs.size(-1)
        
        if self.label_smoothing > 0:
            smooth_targets = torch.zeros_like(inputs)
            smooth_targets.fill_(self.label_smoothing / (num_classes - 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)
            
            log_probs = F.log_softmax(inputs, dim=-1)
            ce_loss = -(smooth_targets * log_probs).sum(dim=-1)
            
            if self.alpha is not None:
                alpha_t = self.alpha[targets]
                ce_loss = alpha_t * ce_loss
        else:
            ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()


class MultiHeadCrossModalAttention(nn.Module):
    def __init__(self, dim, num_heads=4, dropout=0.1):
        super().__init__()
        assert dim % num_heads == 0
        
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(dim)
        
    def forward(self, query, key_value):
        B, D = query.shape
        
        query = query.unsqueeze(1)
        key_value = key_value.unsqueeze(1)
        
        Q = self.q_proj(query).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(key_value).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(key_value).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
        
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        attn_output = torch.matmul(attn_weights, V)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, 1, D)
        attn_output = attn_output.squeeze(1)
        
        output = self.out_proj(attn_output)
        output = self.dropout(output)
        output = self.layer_norm(query.squeeze(1) + output)
        
        return output


class TransformerCrossModalFusion(nn.Module):
    def __init__(self, dim, num_heads=4, num_layers=2, dropout=0.1):
        super().__init__()
        
        self.text_to_image_attn = nn.ModuleList([
            MultiHeadCrossModalAttention(dim, num_heads, dropout) 
            for _ in range(num_layers)
        ])
        
        self.image_to_text_attn = nn.ModuleList([
            MultiHeadCrossModalAttention(dim, num_heads, dropout) 
            for _ in range(num_layers)
        ])
        
        self.ffn = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, dim * 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(dim * 4, dim),
                nn.Dropout(dropout),
                nn.LayerNorm(dim)
            ) for _ in range(num_layers)
        ])
        
        self.fusion_proj = nn.Linear(dim * 2, dim)
        self.fusion_norm = nn.LayerNorm(dim)
        
    def forward(self, text_feat, image_feat):
        text_enhanced = text_feat
        image_enhanced = image_feat
        
        for i in range(len(self.text_to_image_attn)):
            text_attended = self.text_to_image_attn[i](text_enhanced, image_enhanced)
            image_attended = self.image_to_text_attn[i](image_enhanced, text_enhanced)
            
            text_enhanced = text_attended + self.ffn[i](text_attended)
            image_enhanced = image_attended + self.ffn[i](image_attended)
        
        fused = torch.cat([text_enhanced, image_enhanced], dim=-1)
        fused = self.fusion_proj(fused)
        fused = self.fusion_norm(fused)
        
        return fused


class HyperConvResidualNorm(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.layer_norm = nn.LayerNorm(out_dim)
        self.residual_proj = None
        if in_dim != out_dim:
            self.residual_proj = nn.Linear(in_dim, out_dim)

    def forward(self, X, H_indices, H_values, H_shape):
        N, E = H_shape
        device = X.device
        residual = X
        
        indices = np.vstack([H_indices[0], H_indices[1]]).astype(np.int64)
        values = H_values.astype(np.float32)
        H = torch.sparse_coo_tensor(
            torch.from_numpy(indices), torch.from_numpy(values), (N, E)
        ).to(device).to_dense()
        
        Dv = H.sum(dim=1, keepdim=True).clamp(min=1)
        De = H.sum(dim=0, keepdim=True).clamp(min=1)
        H_norm = (H / Dv) / De
        out = H_norm @ (H_norm.T @ X)
        out = self.linear(out)
        
        if self.residual_proj is not None:
            residual = self.residual_proj(residual)
        out = out + residual
        out = self.layer_norm(out)
        return torch.relu(out)


class HybridNetV5Transformer(nn.Module):
    def __init__(self, in_text, in_img, hidden=256, num_classes=3, 
                 num_heads=4, num_transformer_layers=2, dropout=0.3):
        super().__init__()
        self.proj_text = nn.Linear(in_text, hidden)
        self.proj_img = nn.Linear(in_img, hidden)
        self.norm_text = nn.LayerNorm(hidden)
        self.norm_img = nn.LayerNorm(hidden)
        
        self.transformer_fusion = TransformerCrossModalFusion(
            dim=hidden, 
            num_heads=num_heads, 
            num_layers=num_transformer_layers,
            dropout=dropout
        )
        
        self.hyper = HyperConvResidualNorm(hidden, hidden)
        
        self.fc1 = nn.Linear(hidden, hidden // 2)
        self.norm_fc1 = nn.LayerNorm(hidden // 2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden // 2, num_classes)
        self.classifier_residual = nn.Linear(hidden, num_classes)

    def forward(self, text_emb, img_emb, H_indices, H_values, H_shape):
        t = self.norm_text(self.proj_text(text_emb))
        t = torch.relu(t)
        v = self.norm_img(self.proj_img(img_emb))
        v = torch.relu(v)
        
        x = self.transformer_fusion(t, v)
        
        x = self.hyper(x, H_indices, H_values, H_shape)
        
        residual = x
        out = self.fc1(x)
        out = self.norm_fc1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        out = out + self.classifier_residual(residual)
        return out


def find_latest_checkpoint(models_dir, pattern="hybrid_v5_transformer_*.pth"):
    """查找最新的 checkpoint"""
    checkpoints = glob.glob(os.path.join(models_dir, pattern))
    if not checkpoints:
        return None
    
    latest = max(checkpoints, key=os.path.getmtime)
    return latest


def save_checkpoint(model, optimizer, scheduler, epoch, best_val, best_models, 
                   no_improve, checkpoint_path):
    """保存完整的训练状态"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_val': best_val,
        'best_models': best_models,
        'no_improve': no_improve
    }
    torch.save(checkpoint, checkpoint_path)
    logger.info(f"Checkpoint saved: {checkpoint_path}")


def load_checkpoint(checkpoint_path, model, optimizer, scheduler):
    """加载完整的训练状态"""
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    start_epoch = checkpoint['epoch'] + 1
    best_val = checkpoint['best_val']
    best_models = checkpoint['best_models']
    no_improve = checkpoint['no_improve']
    
    logger.info(f"Checkpoint loaded from epoch {checkpoint['epoch']}")
    logger.info(f"Best val F1: {best_val:.4f}, No improve: {no_improve}")
    
    return start_epoch, best_val, best_models, no_improve


def load_emb(path):
    d = torch.load(path)
    return [str(i) for i in d['ids']], d['emb']


def load_coo(npz):
    arr = np.load(npz, allow_pickle=True)
    return arr['indices'], arr['values'], tuple(arr['shape'])


FEATURES_DIR = os.path.join(BASE_DIR, "features")
DATA_DIR = os.path.join(BASE_DIR, "data/MVSA_Single")
GRAPHS_DIR = os.path.join(BASE_DIR, "graphs")

device = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"Device: {device}")

ids_t, text_emb = load_emb(os.path.join(FEATURES_DIR, "text_emb.pt"))
ids_i, img_emb = load_emb(os.path.join(FEATURES_DIR, "image_embeddings.pt"))

common_ids = sorted(set(ids_t) & set(ids_i))
text_id2idx = {fid: i for i, fid in enumerate(ids_t)}
img_id2idx = {fid: i for i, fid in enumerate(ids_i)}

t_indices = [text_id2idx[fid] for fid in common_ids]
i_indices = [img_id2idx[fid] for fid in common_ids]

text_emb = text_emb[t_indices]
img_emb = img_emb[i_indices]
ids_t = common_ids

labels_df = pd.read_csv(os.path.join(DATA_DIR, "label.txt"), sep="\t", header=None, names=["id", "label"])
label_map = {"positive": 0, "neutral": 1, "negative": 2}
id2label = {str(row["id"]): label_map[row["label"]] for _, row in labels_df.iterrows()}

splits = json.load(open(os.path.join(DATA_DIR, "splits.json"), "r", encoding="utf-8"))
id2idx = {ids_t[i]: i for i in range(len(ids_t))}
train_idx = [id2idx[i] for i in splits['train'] if i in id2idx and i in id2label]
val_idx = [id2idx[i] for i in splits['val'] if i in id2idx and i in id2label]
test_idx = [id2idx[i] for i in splits['test'] if i in id2idx and i in id2label]

labels = torch.tensor([id2label.get(i, 0) for i in ids_t], dtype=torch.long)
H_indices, H_values, H_shape = load_coo(os.path.join(GRAPHS_DIR, "H_joint_kmeans.npz"))

train_labels = labels[train_idx].cpu().numpy()
neutral_indices = [i for i, idx in enumerate(train_idx) if train_labels[i] == 1]
negative_indices = [i for i, idx in enumerate(train_idx) if train_labels[i] == 2]

oversampled_train_idx = train_idx + [train_idx[i] for i in neutral_indices] * 2 + [train_idx[i] for i in negative_indices] * 2

model = HybridNetV5Transformer(
    in_text=text_emb.shape[1], 
    in_img=img_emb.shape[1], 
    hidden=256, 
    num_classes=3,
    num_heads=4,
    num_transformer_layers=2,
    dropout=0.3
)
model.to(device)
text_emb = text_emb.to(device)
img_emb = img_emb.to(device)
labels = labels.to(device)

base_lr = 5e-4
warmup_epochs = 5
max_epochs = 120

opt = torch.optim.Adam(model.parameters(), lr=base_lr * 0.1, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs - warmup_epochs, eta_min=5e-6)

alpha = torch.tensor([1.0, 3.0, 5.0]).to(device)
criterion = FocalLoss(alpha=alpha, gamma=3.0, label_smoothing=0.05)

batch_size = 64
train_dataset = TensorDataset(torch.tensor(oversampled_train_idx, dtype=torch.long))
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

logger.info("\n" + "=" * 80)
logger.info(" 断点续训 - V5 Transformer")
logger.info("=" * 80)

latest_checkpoint = find_latest_checkpoint(MODELS_DIR, "checkpoint_v5_epoch*.pth")

if latest_checkpoint:
    logger.info(f"找到 checkpoint: {latest_checkpoint}")
    start_epoch, best_val, best_models, no_improve = load_checkpoint(
        latest_checkpoint, model, opt, scheduler
    )
    logger.info(f"从 epoch {start_epoch} 继续训练")
else:
    logger.info("未找到 checkpoint，从头开始训练")
    start_epoch = 1
    best_val = 0.0
    best_models = []
    no_improve = 0

logger.info("=" * 80)

patience = 25

for epoch in range(start_epoch, max_epochs + 1):
    if epoch <= warmup_epochs:
        lr = base_lr * (epoch / warmup_epochs)
        for param_group in opt.param_groups:
            param_group['lr'] = lr
        current_lr = lr
    else:
        current_lr = scheduler.get_last_lr()[0]
    
    model.train()
    epoch_loss = 0
    num_batches = 0
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch:3d}/{max_epochs}', ncols=100, leave=False)
    for batch_indices in pbar:
        batch_indices = batch_indices[0].to(device)
        opt.zero_grad()
        logits = model(text_emb, img_emb, H_indices, H_values, H_shape)
        loss = criterion(logits[batch_indices], labels[batch_indices])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        epoch_loss += loss.item()
        num_batches += 1
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    avg_loss = epoch_loss / num_batches
    
    if epoch > warmup_epochs:
        scheduler.step()

    model.eval()
    with torch.no_grad():
        logits_eval = model(text_emb, img_emb, H_indices, H_values, H_shape)
        preds = logits_eval.argmax(dim=1).cpu().numpy()
        labels_np = labels.cpu().numpy()
        
        val_acc = accuracy_score(labels_np[val_idx], preds[val_idx])
        val_f1_macro = f1_score(labels_np[val_idx], preds[val_idx], average='macro')
        val_f1_per_class = f1_score(labels_np[val_idx], preds[val_idx], average=None, zero_division=0)

    saved = ""
    if val_f1_macro > best_val:
        best_val = val_f1_macro
        no_improve = 0
        
        model_path = os.path.join(MODELS_DIR, f"hybrid_v5_transformer_epoch{epoch}_f1{val_f1_macro:.4f}.pth")
        torch.save(model.state_dict(), model_path)
        best_models.append((val_f1_macro, model_path))
        best_models.sort(reverse=True, key=lambda x: x[0])
        if len(best_models) > 3:
            old_model = best_models.pop()[1]
            if os.path.exists(old_model):
                os.remove(old_model)
        
        saved = "  ✓ saved"
    else:
        no_improve += 1
    
    checkpoint_path = os.path.join(MODELS_DIR, f"checkpoint_v5_epoch{epoch}.pth")
    save_checkpoint(model, opt, scheduler, epoch, best_val, best_models, no_improve, checkpoint_path)
    
    old_checkpoints = glob.glob(os.path.join(MODELS_DIR, "checkpoint_v5_epoch*.pth"))
    old_checkpoints = [f for f in old_checkpoints if f != checkpoint_path]
    for old_cp in old_checkpoints:
        if os.path.exists(old_cp):
            os.remove(old_cp)

    logger.info(f"Epoch {epoch:3d} | loss {avg_loss:.4f} | lr {current_lr:.2e} | val_acc {val_acc:.4f} | val_f1 {val_f1_macro:.4f}{saved}")
    
    if epoch % 10 == 0 or saved:
        logger.info(f"          | F1: pos={val_f1_per_class[0]:.3f}, neu={val_f1_per_class[1]:.3f}, neg={val_f1_per_class[2]:.3f}")
    
    if no_improve >= patience:
        logger.info(f"Early stopping at epoch {epoch}")
        break

logger.info(f"\n Best val_f1: {best_val:.4f}")
logger.info("训练完成！")
