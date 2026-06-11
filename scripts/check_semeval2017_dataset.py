"""
SemEval2017 数据集完整性检查脚本
检查项：
1. train/dev/test 是否都存在
2. text 和 label 是否一一对应
3. 是否存在空文本
4. 是否存在非法标签
"""

import os
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).parent.parent

def check_semeval_split(split_name, data_dir):
    """检查单个数据集划分（train/dev/test）"""
    print(f"\n{'=' * 60}")
    print(f"检查 {split_name.upper()} 集")
    print(f"{'=' * 60}")
    
    # 可能的文件名格式
    possible_files = [
        data_dir / f"{split_name}.txt",
        data_dir / f"{split_name}.tsv",
        data_dir / f"SemEval2017-task4-{split_name}.subtask-A.english.txt",
        data_dir / f"twitter-2016{split_name}-A.txt",
        data_dir / "GOLD" / "Subtask_A" / f"twitter-2016{split_name}-A.txt",
        data_dir / "DOWNLOAD" / "Subtask_A" / f"twitter-2016{split_name}-A.txt",
    ]
    
    # 查找存在的文件
    data_file = None
    for f in possible_files:
        if f.exists():
            data_file = f
            break
    
    if data_file is None:
        print(f"❌ 未找到 {split_name} 数据文件！")
        print(f"   尝试过的路径:")
        for f in possible_files:
            print(f"   - {f}")
        return None
    
    print(f"✅ 找到数据文件: {data_file.name}")
    
    # 读取数据
    samples = []
    empty_text_count = 0
    invalid_label_count = 0
    valid_labels = {"positive", "negative", "neutral"}
    
    try:
        with open(data_file, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                
                # 尝试不同的分隔符
                parts = None
                if "\t" in line:
                    parts = line.split("\t")
                else:
                    parts = line.split()
                
                if len(parts) < 2:
                    print(f"   ⚠️  第 {line_num} 行格式错误: {line[:50]}")
                    continue
                
                # 假设格式为: id \t label \t text 或 label \t text
                if len(parts) == 2:
                    label, text = parts
                    sample_id = str(line_num)
                elif len(parts) >= 3:
                    # 可能是 id \t label \t text
                    sample_id = parts[0]
                    label = parts[1]
                    text = " ".join(parts[2:])
                else:
                    continue
                
                # 检查空文本
                if not text.strip():
                    empty_text_count += 1
                
                # 检查标签
                label_lower = label.lower()
                if label_lower not in valid_labels:
                    invalid_label_count += 1
                    if invalid_label_count <= 5:  # 只打印前 5 个
                        print(f"   ⚠️  非法标签: '{label}' (样本 {sample_id})")
                
                samples.append({
                    "id": sample_id,
                    "label": label_lower,
                    "text": text
                })
    
    except Exception as e:
        print(f"❌ 读取文件时出错: {e}")
        return None
    
    # 统计信息
    print(f"\n📊 统计信息:")
    print(f"   - 总样本数: {len(samples)}")
    print(f"   - 空文本数: {empty_text_count} ({empty_text_count/len(samples)*100:.2f}%)")
    print(f"   - 非法标签数: {invalid_label_count} ({invalid_label_count/len(samples)*100:.2f}%)")
    
    # 标签分布
    label_counts = defaultdict(int)
    for sample in samples:
        label_counts[sample["label"]] += 1
    
    print(f"\n   标签分布:")
    for label, count in sorted(label_counts.items()):
        print(f"   - {label}: {count} ({count/len(samples)*100:.2f}%)")
    
    # 文本长度统计
    text_lengths = [len(s["text"].split()) for s in samples]
    avg_length = sum(text_lengths) / len(text_lengths)
    max_length = max(text_lengths)
    min_length = min(text_lengths)
    
    print(f"\n   文本长度（词数）:")
    print(f"   - 平均: {avg_length:.1f}")
    print(f"   - 最大: {max_length}")
    print(f"   - 最小: {min_length}")
    
    return {
        "split": split_name,
        "file": data_file,
        "samples": samples,
        "empty_text_count": empty_text_count,
        "invalid_label_count": invalid_label_count,
        "label_counts": dict(label_counts)
    }

def check_semeval2017_dataset():
    print("=" * 80)
    print("SemEval2017 数据集完整性检查")
    print("=" * 80)
    
    # 查找 SemEval2017 数据目录
    possible_dirs = [
        PROJECT_ROOT / "data" / "Semeval2017_raw",
        PROJECT_ROOT / "data" / "Semeval2017_processed",
        PROJECT_ROOT / "data" / "SemEval2017",
        PROJECT_ROOT / "data" / "semeval2017",
        PROJECT_ROOT / "data" / "SemEval",
        PROJECT_ROOT / "data" / "semeval",
    ]
    
    data_dir = None
    for d in possible_dirs:
        if d.exists():
            data_dir = d
            break
    
    if data_dir is None:
        print(f"\n❌ 未找到 SemEval2017 数据目录！")
        print(f"   尝试过的路径:")
        for d in possible_dirs:
            print(f"   - {d}")
        
        # 列出 data 目录下的所有子目录
        data_root = PROJECT_ROOT / "data"
        if data_root.exists():
            print(f"\n   data 目录下的子目录:")
            for item in data_root.iterdir():
                if item.is_dir():
                    print(f"   - {item.name}")
        return
    
    print(f"\n✅ 找到数据目录: {data_dir}")
    
    # 检查三个划分
    results = {}
    for split in ["train", "dev", "test"]:
        result = check_semeval_split(split, data_dir)
        if result:
            results[split] = result
    
    # 最终汇总
    print(f"\n{'=' * 80}")
    print("最终汇总")
    print(f"{'=' * 80}")
    
    splits_found = list(results.keys())
    print(f"\n✅ 找到的数据划分: {splits_found}")
    
    if len(splits_found) == 3:
        print(f"✅ train/dev/test 都存在")
    else:
        missing = set(["train", "dev", "test"]) - set(splits_found)
        print(f"❌ 缺失的数据划分: {missing}")
    
    total_samples = sum(len(r["samples"]) for r in results.values())
    total_empty = sum(r["empty_text_count"] for r in results.values())
    total_invalid = sum(r["invalid_label_count"] for r in results.values())
    
    print(f"\n📊 总体统计:")
    print(f"   - 总样本数: {total_samples}")
    if total_samples > 0:
        print(f"   - 空文本数: {total_empty} ({total_empty/total_samples*100:.2f}%)")
        print(f"   - 非法标签数: {total_invalid} ({total_invalid/total_samples*100:.2f}%)")
    else:
        print(f"   - 空文本数: {total_empty}")
        print(f"   - 非法标签数: {total_invalid}")
    
    # 检查 text-label 对应性
    print(f"\n✅ text-label 对应性:")
    for split, result in results.items():
        n_samples = len(result["samples"])
        n_labels = sum(result["label_counts"].values())
        if n_samples == n_labels:
            print(f"   - {split}: ✅ 一一对应 ({n_samples} 个)")
        else:
            print(f"   - {split}: ❌ 不对应 (样本: {n_samples}, 标签: {n_labels})")
    
    # 最终结论
    print(f"\n{'=' * 80}")
    print("最终结论")
    print(f"{'=' * 80}")
    
    if len(splits_found) == 3:
        print(f"✅ train/dev/test 都存在")
    else:
        print(f"❌ 部分数据划分缺失")
    
    if total_empty == 0:
        print(f"✅ 不存在空文本")
    else:
        print(f"⚠️  存在 {total_empty} 个空文本")
    
    if total_invalid == 0:
        print(f"✅ 不存在非法标签")
    else:
        print(f"⚠️  存在 {total_invalid} 个非法标签")
    
    print(f"\n{'=' * 80}\n")

if __name__ == "__main__":
    check_semeval2017_dataset()
