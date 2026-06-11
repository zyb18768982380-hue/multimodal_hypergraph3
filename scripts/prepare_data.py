import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_txt(path: str):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for i in range(0, len(lines), 4):
        text = lines[i].strip()
        aspect = lines[i+1].strip()
        label = lines[i+2].strip()
        image = lines[i+3].strip()

        data.append({"text": text, "aspect": aspect, "label": int(label), "image": image})

    return pd.DataFrame(data)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--path",
        type=str,
        default=str(PROJECT_ROOT / "data" / "TomBERT-master" / "absa_data" / "twitter2015" / "train.txt"),
    )
    args = ap.parse_args()

    p = Path(str(args.path))
    if not p.is_absolute():
        p = (PROJECT_ROOT / p).resolve()
    if not p.exists():
        raise FileNotFoundError(f"File not found: {str(p)}")

    df = load_txt(str(p))
    print(df.head())
    print("size:", len(df))


if __name__ == "__main__":
    main()