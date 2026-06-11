from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent.parent  # 项目根目录
SEMEVAL_RAW = ROOT / "data" / "Semeval2017_raw"
TOMBERT = ROOT / "data" / "TomBERT-master"

def print_title(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)

def list_dir(path, max_depth=2, prefix=""):
    path = Path(path)
    if not path.exists():
        print(f"[NOT FOUND] {path}")
        return
    print(f"[DIR] {path}")
    if max_depth < 0:
        return
    for item in sorted(path.iterdir()):
        print(f"{prefix}- {item.name}")
        if item.is_dir() and max_depth > 0:
            list_dir(item, max_depth=max_depth - 1, prefix=prefix + "  ")

def head_file(path, n=5):
    path = Path(path)
    print(f"\n[HEAD] {path}")
    if not path.exists():
        print("  File not found.")
        return
    try:
        with open(path, "r", encoding="utf-8") as f:
            for i in range(n):
                line = f.readline()
                if not line:
                    break
                print(f"{i+1}: {line.rstrip()}")
    except UnicodeDecodeError:
        try:
            with open(path, "r", encoding="latin-1") as f:
                for i in range(n):
                    line = f.readline()
                    if not line:
                        break
                    print(f"{i+1}: {line.rstrip()}")
        except Exception as e:
            print(f"  Failed to read: {e}")
    except Exception as e:
        print(f"  Failed to read: {e}")

def count_lines(path):
    path = Path(path)
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return sum(1 for _ in f)
    except:
        try:
            with open(path, "r", encoding="latin-1") as f:
                return sum(1 for _ in f)
        except:
            return None

def inspect_semeval():
    print_title("1. Inspect SemEval2017_raw")
    list_dir(SEMEVAL_RAW, max_depth=2)

    # 尝试遍历所有 txt/tsv 文件
    files = list(SEMEVAL_RAW.rglob("*.txt")) + list(SEMEVAL_RAW.rglob("*.tsv"))
    files = sorted(files)
    print(f"\nFound {len(files)} text-like files under SemEval2017_raw")
    for f in files[:20]:
        print(f"- {f}")

    for f in files[:10]:
        head_file(f, n=3)
        line_count = count_lines(f)
        print(f"  Total lines: {line_count}")

def inspect_tombert_twitter():
    print_title("2. Inspect TomBERT-master/twitter")
    twitter_dir = TOMBERT / "absa_data" / "twitter"
    list_dir(twitter_dir, max_depth=1)

    for name in ["train.tsv", "dev.tsv", "test.tsv", "train.txt", "dev.txt", "test.txt"]:
        f = twitter_dir / name
        head_file(f, n=5)
        line_count = count_lines(f)
        print(f"  Total lines: {line_count}")

def inspect_twitter2015():
    print_title("3. Inspect TomBERT-master/twitter2015")
    t15_dir = TOMBERT / "absa_data" / "twitter2015"
    list_dir(t15_dir, max_depth=2)

    for name in ["train.tsv", "dev.tsv", "test.tsv", "train.txt", "dev.txt", "test.txt"]:
        f = t15_dir / name
        head_file(f, n=8)
        line_count = count_lines(f)
        print(f"  Total lines: {line_count}")

    # 统计图片文件数量
    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    img_files = [p for p in t15_dir.rglob("*") if p.suffix.lower() in img_exts]
    print(f"\nImage files found under twitter2015: {len(img_files)}")
    for p in img_files[:10]:
        print(f"- {p}")

if __name__ == "__main__":
    inspect_semeval()
    inspect_tombert_twitter()
    inspect_twitter2015()