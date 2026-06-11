# 断点续训使用指南

## 📌 功能说明

当训练被中断（手动停止、断电、崩溃等），可以从上次保存的 checkpoint 继续训练，无需从头开始。

---

## 🚀 在 PyCharm 中使用断点续训

### **方法 1: 使用专用的断点续训脚本（推荐）**

1. **打开 PyCharm**
2. **打开文件**: `scripts/train_resume.py`
3. **运行脚本**: 
   - 点击右键 → Run 'train_resume'
   - 或者点击右上角的绿色运行按钮
4. **脚本会自动**:
   - 查找最新的 checkpoint 文件
   - 加载模型、优化器、学习率调度器的状态
   - 从中断的 epoch 继续训练

### **方法 2: 手动指定 checkpoint 路径**

如果想从特定的 checkpoint 恢复，修改 `train_resume.py`:

```python
# 在脚本中找到这一行
latest_checkpoint = find_latest_checkpoint(MODELS_DIR, "checkpoint_v5_epoch*.pth")

# 改为手动指定
latest_checkpoint = "c:/Users/17622/multimodal_hypergraph/models/checkpoint_v5_epoch25.pth"
```

---

## 📁 Checkpoint 文件说明

### **文件位置**
```
models/
├── checkpoint_v5_epoch25.pth          # 训练状态 checkpoint (最新)
├── hybrid_v5_transformer_epoch20_f1*.pth  # 最佳模型 1
├── hybrid_v5_transformer_epoch18_f1*.pth  # 最佳模型 2
└── hybrid_v5_transformer_epoch15_f1*.pth  # 最佳模型 3
```

### **Checkpoint 包含的信息**
- ✅ 模型权重 (model_state_dict)
- ✅ 优化器状态 (optimizer_state_dict)
- ✅ 学习率调度器状态 (scheduler_state_dict)
- ✅ 当前 epoch
- ✅ 最佳验证 F1 分数
- ✅ Top-3 最佳模型列表
- ✅ Early stopping 计数器

---

## 🔧 PyCharm 运行配置

### **创建运行配置**

1. **打开 Run → Edit Configurations**
2. **点击 + → Python**
3. **配置如下**:
   - **Name**: `Resume Training V5`
   - **Script path**: `c:\Users\17622\multimodal_hypergraph\scripts\train_resume.py`
   - **Working directory**: `c:\Users\17622\multimodal_hypergraph`
   - **Python interpreter**: 选择您的 Python 环境
4. **点击 OK**

### **快捷键**
- **运行**: `Shift + F10`
- **调试**: `Shift + F9`
- **停止**: `Ctrl + F2`

---

## 💡 使用场景

### **场景 1: 训练中途需要暂停**
```bash
# 在 PyCharm 中按 Ctrl+F2 停止训练
# 稍后运行 train_resume.py 继续
```

### **场景 2: 训练崩溃或断电**
```bash
# 直接运行 train_resume.py
# 会自动从最后保存的 checkpoint 恢复
```

### **场景 3: 想调整训练参数后继续**
```python
# 修改 train_resume.py 中的参数
max_epochs = 150  # 延长训练
patience = 30     # 增加耐心

# 然后运行，会从上次的 epoch 继续，但使用新参数
```

---

## ⚠️ 注意事项

### **1. Checkpoint 自动清理**
- 每次训练只保留**最新的 1 个 checkpoint**
- Top-3 最佳模型会一直保留
- 旧的 checkpoint 会自动删除（节省空间）

### **2. 学习率恢复**
- 学习率调度器状态会完整恢复
- 如果在 warmup 阶段中断，会继续 warmup
- 如果在 cosine annealing 阶段中断，会继续衰减

### **3. Early Stopping 计数器**
- `no_improve` 计数器会恢复
- 如果已经 20 个 epoch 没提升，再训练 5 个 epoch 就会停止

---

## 📊 查看训练进度

### **方法 1: 查看日志文件**
```bash
# 打开日志文件
logs/train_resume.log

# 查找关键信息
- "Checkpoint loaded from epoch X"  # 从哪个 epoch 恢复
- "Best val F1: 0.xxxx"             # 当前最佳分数
- "No improve: X"                   # Early stopping 计数
```

### **方法 2: 查看 PyCharm 控制台**
训练时会实时显示:
```
Checkpoint loaded from epoch 25
Best val F1: 0.4687, No improve: 5
从 epoch 26 继续训练
================================================================================
Epoch  26 | loss 0.1433 | lr 4.64e-04 | val_acc 0.5235 | val_f1 0.4424
```

---

## 🎯 完整示例

### **示例: 训练被中断后恢复**

**1. 原始训练 (train_new_dataset_v5_transformer.py)**
```
Epoch  20 | loss 0.1591 | lr 4.82e-04 | val_acc 0.5398 | val_f1 0.4559  ✓ saved
Epoch  21 | loss 0.1552 | lr 4.80e-04 | val_acc 0.5158 | val_f1 0.4346
Epoch  22 | loss 0.1565 | lr 4.77e-04 | val_acc 0.5286 | val_f1 0.4361
# 按 Ctrl+F2 停止
```

**2. 恢复训练 (train_resume.py)**
```
找到 checkpoint: models/checkpoint_v5_epoch22.pth
Checkpoint loaded from epoch 22
Best val F1: 0.4559, No improve: 2
从 epoch 23 继续训练
================================================================================
Epoch  23 | loss 0.1527 | lr 4.74e-04 | val_acc 0.5367 | val_f1 0.4335
Epoch  24 | loss 0.1503 | lr 4.71e-04 | val_acc 0.5454 | val_f1 0.4416
# 无缝继续训练！
```

---

## 🔍 故障排查

### **问题 1: 找不到 checkpoint**
```
未找到 checkpoint，从头开始训练
```
**原因**: `models/` 目录下没有 `checkpoint_v5_epoch*.pth` 文件

**解决**: 
- 检查是否运行过 V5 训练脚本
- 或者手动指定其他版本的 checkpoint

### **问题 2: 加载 checkpoint 失败**
```
Error: KeyError: 'model_state_dict'
```
**原因**: 尝试加载的是模型文件，不是 checkpoint 文件

**解决**: 
- Checkpoint 文件名格式: `checkpoint_v5_epoch*.pth`
- 模型文件名格式: `hybrid_v5_transformer_epoch*.pth`
- 确保加载的是 checkpoint 文件

### **问题 3: 模型架构不匹配**
```
Error: size mismatch for proj_text.weight
```
**原因**: checkpoint 的模型架构与当前代码不一致

**解决**: 
- 确保使用相同版本的模型代码
- 或者从头开始训练

---

## 📝 总结

**断点续训的优势**:
- ✅ 节省时间：无需从头训练
- ✅ 灵活性：可以随时暂停和恢复
- ✅ 安全性：自动保存训练状态
- ✅ 便捷性：一键恢复训练

**在 PyCharm 中使用**:
1. 打开 `scripts/train_resume.py`
2. 点击运行按钮
3. 自动从上次中断处继续

就是这么简单！🎉
