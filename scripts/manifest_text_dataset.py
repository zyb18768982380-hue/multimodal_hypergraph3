import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
from torch.utils.data import Dataset

from PIL import Image


URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)\S+")
MENTION_RE = re.compile(r"(?<!\w)@\w+")
HASHTAG_RE = re.compile(r"(?<!\w)#\w+")

EMOJI_RE = re.compile(
    "["
    "\U0001F1E0-\U0001F1FF"
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\u2600-\u26FF"
    "\u2700-\u27BF"
    "]"
)

EMOTICON_RE = re.compile(r"(?:<3|\^_\^|T_T|-_-|xD|XD|[:;=8][\-o\*\']?[\)\]\(\[dDpP/\:\}\{@\|\\])")


def maybe_unescape(text: str) -> str:
    if "\\u" not in text and "\\U" not in text and "\\x" not in text:
        return text

    def _decode_match(m: re.Match) -> str:
        s = m.group(0)
        try:
            return bytes(s, "utf-8").decode("unicode_escape")
        except Exception:
            return s

    return re.sub(r"(\\u[0-9a-fA-F]{4}|\\U[0-9a-fA-F]{8}|\\x[0-9a-fA-F]{2})", _decode_match, text)


@dataclass
class TextStandardizeConfig:
    unescape: bool = True
    lower: bool = False
    normalize_whitespace: bool = True
    replace_url: bool = False
    replace_mention: bool = False
    replace_hashtag: bool = False


def standardize_text(text: str, cfg: TextStandardizeConfig) -> str:
    if cfg.unescape:
        text = maybe_unescape(text)

    if cfg.replace_url:
        text = URL_RE.sub("<URL>", text)
    if cfg.replace_mention:
        text = MENTION_RE.sub("<USER>", text)
    if cfg.replace_hashtag:
        text = HASHTAG_RE.sub("<HASHTAG>", text)

    if cfg.normalize_whitespace:
        text = re.sub(r"\s+", " ", text).strip()

    if cfg.lower:
        text = text.lower()

    return text


def label_to_int(label: Any, label_map: Optional[Dict[str, int]]) -> int:
    if isinstance(label, bool):
        raise ValueError(f"Invalid label type: {type(label)}")
    if isinstance(label, int):
        return int(label)
    if isinstance(label, str):
        s = label.strip()
        if label_map is not None:
            k = s.lower()
            if k in label_map:
                return int(label_map[k])
        if s.isdigit() or (s.startswith("-") and s[1:].isdigit()):
            return int(s)
    raise ValueError(f"Cannot convert label to int: {label!r}")


def iter_manifest(paths: Sequence[Union[str, Path]]) -> Iterable[Dict[str, Any]]:
    for p in paths:
        path = Path(p)
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield json.loads(line)


class ManifestTextDataset(Dataset):
    def __init__(
        self,
        manifest_paths: Sequence[Union[str, Path]],
        splits: Sequence[str],
        label_map: Optional[Dict[str, int]] = None,
        text_field: str = "text",
        text_cfg: Optional[TextStandardizeConfig] = None,
        return_image: bool = False,
        require_image_exists: bool = False,
        project_root: Optional[Union[str, Path]] = None,
        return_emoji: bool = False,
        return_emoticon: bool = False,
        append_emoji: bool = False,
        append_emoticon: bool = False,
        append_max_items: int = 0,
        max_samples: int = 0,
    ):
        self.manifest_paths = [str(p) for p in manifest_paths]
        self.splits = set(str(s) for s in splits)
        self.label_map = label_map
        self.text_field = str(text_field).strip() if str(text_field).strip() else "text"
        self.text_cfg = text_cfg or TextStandardizeConfig()
        self.return_image = bool(return_image)
        self.require_image_exists = bool(require_image_exists)
        self.project_root = Path(project_root) if project_root is not None else None
        self.return_emoji = bool(return_emoji)
        self.return_emoticon = bool(return_emoticon)
        self.append_emoji = bool(append_emoji)
        self.append_emoticon = bool(append_emoticon)
        self.append_max_items = int(append_max_items)

        self.items: List[Dict[str, Any]] = []
        kept = 0
        for obj in iter_manifest(manifest_paths):
            sp = str(obj.get("split", ""))
            if sp not in self.splits:
                continue
            if self.text_field not in obj:
                continue
            if "label" not in obj:
                continue

            text = standardize_text(str(obj[self.text_field]), self.text_cfg)
            if not text:
                continue

            image_path = str(obj.get("image_path", ""))
            image_exists = bool(obj.get("image_exists", False))
            if self.require_image_exists and not image_exists:
                continue
            if self.return_image and image_path and self.project_root is not None:
                p = Path(image_path)
                if not p.is_absolute():
                    image_path = str(self.project_root / p)

            emoji_list: List[str] = []
            emoticon_list: List[str] = []
            if self.return_emoji or self.append_emoji:
                emoji_list = EMOJI_RE.findall(text)
            if self.return_emoticon or self.append_emoticon:
                emoticon_list = EMOTICON_RE.findall(text)

            if self.append_max_items > 0:
                if emoji_list:
                    emoji_list = emoji_list[: self.append_max_items]
                if emoticon_list:
                    emoticon_list = emoticon_list[: self.append_max_items]

            if self.append_emoji and emoji_list:
                text = f"{text} <EMOJI> {' '.join(emoji_list)}"
            if self.append_emoticon and emoticon_list:
                text = f"{text} <EMOTICON> {' '.join(emoticon_list)}"

            y = label_to_int(obj["label"], label_map)

            item = {
                "id": str(obj.get("id", "")),
                "text": text,
                "label": y,
                "split": sp,
                "source_file": str(obj.get("source_file", "")),
                "dataset": str(obj.get("dataset", "")),
            }

            if self.return_image:
                item["image_path"] = image_path
                item["image_exists"] = bool(image_exists)

            if self.return_emoji:
                item["emoji_list"] = emoji_list
            if self.return_emoticon:
                item["emoticon_list"] = emoticon_list

            self.items.append(item)
            kept += 1
            if int(max_samples) > 0 and kept >= int(max_samples):
                break

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.items[idx]


def build_text_collate_fn(
    tokenizer,
    max_length: int,
    include_extra: bool = False,
    emoji_vocab: Optional[Dict[str, int]] = None,
    emoticon_vocab: Optional[Dict[str, int]] = None,
    emoji_max_len: int = 0,
    emoticon_max_len: int = 0,
    image_processor=None,
    on_bad_image: str = "error",
):
    def collate(batch: List[Dict[str, Any]]) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, Optional[Dict[str, Any]]]:
        texts = [x["text"] for x in batch]
        labels = torch.tensor([int(x["label"]) for x in batch], dtype=torch.long)

        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=int(max_length),
            return_tensors="pt",
        )

        model_batch = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
        }
        if "token_type_ids" in enc:
            model_batch["token_type_ids"] = enc["token_type_ids"]

        if image_processor is not None:
            on_bad = str(on_bad_image)
            images = []
            for x in batch:
                ip = str(x.get("image_path", ""))
                try:
                    if not ip:
                        raise FileNotFoundError("empty image_path")
                    images.append(Image.open(ip).convert("RGB"))
                except Exception:
                    if on_bad == "blank":
                        images.append(Image.new("RGB", (224, 224), (0, 0, 0)))
                    else:
                        raise

            img_inputs = image_processor(images=images, return_tensors="pt")
            if "pixel_values" in img_inputs:
                model_batch["pixel_values"] = img_inputs["pixel_values"]

        def _encode_list_features(
            lists: List[List[str]],
            vocab: Dict[str, int],
            max_len: int,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            bsz = len(lists)
            pad_id = int(vocab.get("<PAD>", 0))
            unk_id = int(vocab.get("<UNK>", 1))

            seqs: List[List[int]] = []
            for xs in lists:
                ids = [int(vocab.get(str(t), unk_id)) for t in xs]
                if int(max_len) > 0:
                    ids = ids[: int(max_len)]
                seqs.append(ids)

            max_l = max((len(s) for s in seqs), default=0)
            if int(max_len) > 0:
                max_l = min(max_l, int(max_len))
            max_l = max(1, int(max_l))

            ids_t = torch.full((bsz, max_l), fill_value=pad_id, dtype=torch.long)
            mask_t = torch.zeros((bsz, max_l), dtype=torch.bool)
            for i, s in enumerate(seqs):
                if not s:
                    continue
                cur = s[:max_l]
                ids_t[i, : len(cur)] = torch.tensor(cur, dtype=torch.long)
                mask_t[i, : len(cur)] = True
            return ids_t, mask_t

        want_extra = bool(include_extra)
        extra = None
        if want_extra:
            extra = {
                "ids": [x["id"] for x in batch],
                "split": [x["split"] for x in batch],
                "source_file": [x["source_file"] for x in batch],
                "dataset": [x["dataset"] for x in batch],
            }
            if "image_path" in batch[0]:
                extra["image_path"] = [x.get("image_path", "") for x in batch]
                extra["image_exists"] = [bool(x.get("image_exists", False)) for x in batch]
            if "emoji_list" in batch[0]:
                extra["emoji_list"] = [x.get("emoji_list", []) for x in batch]
            if "emoticon_list" in batch[0]:
                extra["emoticon_list"] = [x.get("emoticon_list", []) for x in batch]

        if emoji_vocab is not None:
            emoji_lists = [x.get("emoji_list", []) for x in batch]
            ids_t, mask_t = _encode_list_features(emoji_lists, emoji_vocab, int(emoji_max_len))
            model_batch["emoji_ids"] = ids_t
            model_batch["emoji_mask"] = mask_t
            if extra is not None:
                extra["emoji_ids"] = ids_t
                extra["emoji_mask"] = mask_t

        if emoticon_vocab is not None:
            emoticon_lists = [x.get("emoticon_list", []) for x in batch]
            ids_t, mask_t = _encode_list_features(emoticon_lists, emoticon_vocab, int(emoticon_max_len))
            model_batch["emoticon_ids"] = ids_t
            model_batch["emoticon_mask"] = mask_t
            if extra is not None:
                extra["emoticon_ids"] = ids_t
                extra["emoticon_mask"] = mask_t

        return model_batch, labels, extra

    return collate
