"""
MVSA 数据集完整性检查脚本
检查项：
1. 文本文件是否存在
2. 图片路径是否有效
3. 标签是否完整
4. 是否能提取 Emoji
"""

import os
import re
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).parent.parent
MVSA_DATA_DIR = PROJECT_ROOT / "data" / "MVSA" / "data"
MVSA_LABEL_FILE = PROJECT_ROOT / "data" / "MVSA" / "labelResultAll.txt"

def has_emoji(text):
    """检测文本中是否包含 Emoji"""
    # Emoji Unicode 范围
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"  # emoticons
        "\U0001F300-\U0001F5FF"  # symbols & pictographs
        "\U0001F680-\U0001F6FF"  # transport & map symbols
        "\U0001F1E0-\U0001F1FF"  # flags (iOS)
        "\U00002702-\U000027B0"
        "\U000024C2-\U0001F251"
        "\U0001F900-\U0001F9FF"  # Supplemental Symbols and Pictographs
        "\U0001FA00-\U0001FA6F"  # Chess Symbols
        "\U00002600-\U000026FF"  # Miscellaneous Symbols
        "]+",
        flags=re.UNICODE
    )
    return bool(emoji_pattern.search(text))

def extract_emojis(text):
    """提取文本中的所有 Emoji"""
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"
        "\U0001F300-\U0001F5FF"
        "\U0001F680-\U0001F6FF"
        "\U0001F1E0-\U0001F1FF"
        "\U00002702-\U000027B0"
        "\U000024C2-\U0001F251"
        "\U0001F900-\U0001F9FF"
        "\U0001FA00-\U0001FA6F"
        "\U00002600-\U000026FF"
        "]+",
        flags=re.UNICODE
    )
    return emoji_pattern.findall(text)

def check_mvsa_dataset():
    print("=" * 80)
    print("MVSA 数据集完整性检查")
    print("=" * 80)
    
    # 1. 检查标签文件是否存在
    print(f"\n[1] 检查标签文件: {MVSA_LABEL_FILE}")
    if not MVSA_LABEL_FILE.exists():
        print(f"❌ 标签文件不存在！")
        return
    print(f"✅ 标签文件存在")
    
    # 2. 读取标签文件
    print(f"\n[2] 读取标签文件...")
    labels = {}
    with open(MVSA_LABEL_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 2:
                sample_id = parts[0]
                label = parts[1]
                labels[sample_id] = label
    
    print(f"✅ 共读取 {len(labels)} 个标签")
    
    # 统计标签分布
    label_counts = defaultdict(int)
    for label in labels.values():
        label_counts[label] += 1
    print(f"   标签分布: {dict(label_counts)}")
    
    # 3. 检查数据目录
    print(f"\n[3] 检查数据目录: {MVSA_DATA_DIR}")
    if not MVSA_DATA_DIR.exists():
        print(f"❌ 数据目录不存在！")
        return
    print(f"✅ 数据目录存在")
    
    # 4. 检查每个样本的文本和图片
    print(f"\n[4] 检查样本文件...")
    
    missing_text = []
    missing_image = []
    missing_label = []
    empty_text = []
    samples_with_emoji = []
    emoji_examples = []
    
    total_samples = len(labels)
    
    for i, (sample_id, label) in enumerate(labels.items(), 1):
        if i % 1000 == 0:
            print(f"   进度: {i}/{total_samples}")
        
        text_file = MVSA_DATA_DIR / f"{sample_id}.txt"
        image_file = MVSA_DATA_DIR / f"{sample_id}.jpg"
        
        # 检查文本文件
        if not text_file.exists():
            missing_text.append(sample_id)
            continue
        
        # 检查图片文件
        if not image_file.exists():
            missing_image.append(sample_id)
        
        # 读取文本内容
        try:
            with open(text_file, "r", encoding="utf-8") as f:
                text = f.read().strip()
            
            # 检查空文本
            if not text:
                empty_text.append(sample_id)
            
            # 检查 Emoji
            if has_emoji(text):
                samples_with_emoji.append(sample_id)
                emojis = extract_emojis(text)
                if len(emoji_examples) < 10:  # 保存前 10 个例子
                    emoji_examples.append({
                        "id": sample_id,
                        "text": text,
                        "emojis": emojis,
                        "label": label
                    })
        except Exception as e:
            print(f"   ⚠️  读取文本文件 {sample_id}.txt 时出错: {e}")
    
    # 5. 输出检查结果
    print(f"\n{'=' * 80}")
    print("检查结果汇总")
    print(f"{'=' * 80}")
    
    print(f"\n📊 总样本数: {total_samples}")
    
    print(f"\n✅ 文本文件:")
    print(f"   - 缺失: {len(missing_text)} 个")
    if missing_text:
        print(f"   - 示例: {missing_text[:5]}")
    
    print(f"\n✅ 图片文件:")
    print(f"   - 缺失: {len(missing_image)} 个")
    if missing_image:
        print(f"   - 示例: {missing_image[:5]}")
    
    print(f"\n✅ 空文本:")
    print(f"   - 数量: {len(empty_text)} 个")
    if empty_text:
        print(f"   - 示例: {empty_text[:5]}")
    
    print(f"\n😊 Emoji 检测:")
    print(f"   - 包含 Emoji 的样本: {len(samples_with_emoji)} 个 ({len(samples_with_emoji)/total_samples*100:.2f}%)")
    
    if emoji_examples:
        print(f"\n   示例（前 10 个）:")
        for i, ex in enumerate(emoji_examples, 1):
            print(f"\n   [{i}] ID: {ex['id']}, Label: {ex['label']}")
            print(f"       Text: {ex['text']}")
            print(f"       Emojis: {ex['emojis']}")
    else:
        print(f"   ⚠️  未检测到任何 Emoji！")
    
    # 6. 最终结论
    print(f"\n{'=' * 80}")
    print("最终结论")
    print(f"{'=' * 80}")
    
    if missing_text:
        print(f"❌ 有 {len(missing_text)} 个样本缺失文本文件")
    else:
        print(f"✅ 所有样本都有文本文件")
    
    if missing_image:
        print(f"❌ 有 {len(missing_image)} 个样本缺失图片文件")
    else:
        print(f"✅ 所有样本都有图片文件")
    
    if empty_text:
        print(f"⚠️  有 {len(empty_text)} 个样本的文本为空")
    else:
        print(f"✅ 所有样本的文本都非空")
    
    if samples_with_emoji:
        print(f"✅ 可以从文本中提取 Emoji（{len(samples_with_emoji)} 个样本包含 Emoji）")
    else:
        print(f"❌ 无法从文本中提取 Emoji（所有样本都不包含 Emoji）")
    
    print(f"\n{'=' * 80}\n")

if __name__ == "__main__":
    check_mvsa_dataset()
