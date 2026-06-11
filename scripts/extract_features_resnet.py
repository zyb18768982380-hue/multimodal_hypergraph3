import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"


from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import torch
from tqdm import tqdm

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data/MVSA_Single")
OUT_DIR = os.path.join(BASE_DIR, "features")
os.makedirs(OUT_DIR, exist_ok=True)

# 加载 CLIP ViT（替代 ResNet，因 ResNet 下载损坏）
model_name = "openai/clip-vit-base-patch32"
processor = CLIPProcessor.from_pretrained(model_name)
model = CLIPModel.from_pretrained(model_name).to(device).eval()

# 收集图片路径
all_ids, all_img_paths = [], []
for split in ["train", "test", "val"]:
    img_dir = os.path.join(DATA_DIR, split, "images")
    if not os.path.exists(img_dir):
        continue
    for fname in os.listdir(img_dir):
        fid = os.path.splitext(fname)[0]
        all_ids.append(fid)
        all_img_paths.append(os.path.join(img_dir, fname))

print(f"图片数: {len(all_ids)}")

# 提取图像特征
img_embs = []
valid_ids_final = []
skipped_count = 0

for i in tqdm(range(len(all_img_paths)), desc="提取图像特征"):
    img_path = all_img_paths[i]
    img_id = all_ids[i]
    
    try:
        img = Image.open(img_path).convert("RGB")
        inputs = processor(images=[img], return_tensors="pt").to(device)
        with torch.no_grad():
            feats = model.get_image_features(**inputs).cpu()
        img_embs.append(feats)
        valid_ids_final.append(img_id)
    except Exception as e:
        skipped_count += 1
        if skipped_count <= 10:
            print(f"\n跳过损坏图片: {img_id} - {e}")
        continue

print(f"\n成功处理: {len(valid_ids_final)} 张图片")
print(f"跳过损坏: {skipped_count} 张图片")

all_ids = valid_ids_final

image_embeddings = torch.cat(img_embs, dim=0)

# 保存（符合要求的文件名）
torch.save({"ids": all_ids, "emb": image_embeddings}, os.path.join(OUT_DIR, "image_embeddings.pt"))
print(f"图像特征: {image_embeddings.shape}")  # [N, 512]
print(f"保存至: {OUT_DIR}/image_embeddings.pt")