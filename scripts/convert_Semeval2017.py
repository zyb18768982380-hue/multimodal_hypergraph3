from pathlib import Path
import pandas as pd


RAW_DIR = Path("data/raw/semeval2017/Subtask_A/DOWNLOAD")
OUT_DIR = Path("data/processed/semeval2017")
OUT_DIR.mkdir(parents=True, exist_ok=True)


LABEL_MAP = {
    "positive": "positive",
    "neutral": "neutral",
    "negative": "negative",
}


def read_semeval_file(file_path: Path) -> pd.DataFrame:
    rows = []

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        for line_id, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line.strip():
                continue

            parts = line.split("\t")

            # 你的文件格式是: id \t label \t text
            if len(parts) < 3:
                print(f"[WARN] 跳过格式异常行 {line_id}: {line}")
                continue

            sample_id = parts[0].strip()
            label = parts[1].strip().lower()
            text = "\t".join(parts[2:]).strip()  # 防止文本里也有tab

            if label not in LABEL_MAP:
                print(f"[WARN] 未知标签，跳过行 {line_id}: {label}")
                continue

            rows.append({
                "id": sample_id,
                "text": text,
                "label": LABEL_MAP[label]
            })

    return pd.DataFrame(rows)


def main():
    split_map = {
        "twitter-2016train-A.txt": "train.csv",
        "twitter-2016dev-A.txt": "dev.csv",
        "twitter-2016test-A.txt": "test.csv",
    }

    for src_name, out_name in split_map.items():
        src_path = RAW_DIR / src_name
        out_path = OUT_DIR / out_name

        if not src_path.exists():
            print(f"[ERROR] 文件不存在: {src_path}")
            continue

        df = read_semeval_file(src_path)
        df.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"[OK] 保存: {out_path} | 样本数: {len(df)}")


if __name__ == "__main__":
    main()