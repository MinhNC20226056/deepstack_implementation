# dataset.py
# VisText chart-captioning dataset utilities and PyTorch Dataset class.

import json
import os
import copy
from PIL import Image
from torch.utils.data import Dataset

# ── VisText prompt prefixes (from the official VisText repo) ─────────────────
PROMPT_L1   = "translate chart to L1: "
PROMPT_L2L3 = "translate chart to L2L3: "

SYSTEM_MSG = "You are a helpful assistant specialized in analyzing charts."


# ── I/O helpers ──────────────────────────────────────────────────────────────

def load_vistext_json(json_path: str):
    """Load a VisText annotation JSON file as a list of dicts."""
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def img_path_from_id(image_root: str, img_id: str,
                     exts=(".png", ".jpg", ".jpeg", ".webp")):
    """Resolve the image file path from an image id."""
    for ext in exts:
        p = os.path.join(image_root, f"{img_id}{ext}")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        f"Could not find image for img_id={img_id} under {image_root}"
    )


# ── prompt builders ───────────────────────────────────────────────────────────

def make_caption_user_text(level: str, include_datatable: bool, sample: dict) -> str:
    prefix = PROMPT_L1 if level == "L1" else PROMPT_L2L3

    if level == "L1":
        instr = "Write a structural caption: chart type, axes, ranges/scales."
    else:
        instr = "Write a trend/statistics caption: key trends, notable changes, approximate values."

    if include_datatable:
        return (
            prefix
            + "\n[DATATABLE]\n" + sample["datatable"]
            + "\n\n" + instr
        )
    return prefix + instr


def make_tablegen_user_text() -> str:
    return (
        "Extract the underlying data table from this chart image.\n"
        "Output the table in the linearized style."
    )


def format_messages_with_image_placeholder(user_text: str, assistant_text: str):
    """Build a two-turn message list with an image placeholder."""
    user_text2 = SYSTEM_MSG + "\n\n" + user_text
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": "__IMAGE__"},
                {"type": "text",  "text": user_text2},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": assistant_text}],
        },
    ]


# ── dataset builder ───────────────────────────────────────────────────────────

def build_multitask_sft_lists(
    records: list,
    image_root: str,
    splits=("train", "validation"),
    do_L1=True,
    do_L2L3=True,
    cap_prompt_only=True,
    cap_prompt_plus_datatable=True,
    do_tablegen=True,
):
    """
    Build (train_list, val_list) of task dicts from VisText records.

    Each dict has keys: task, caption_id, img_id, image_path, messages.
    """
    train_list, val_list = [], []

    for r in records:
        if r.get("split") not in splits:
            continue

        out        = train_list if r["split"] == "train" else val_list
        image_path = img_path_from_id(image_root, r["img_id"])

        # -- L1 captions --
        if do_L1:
            if cap_prompt_only:
                out.append({
                    "task":       "caption_L1_prompt_only",
                    "caption_id": r["caption_id"],
                    "img_id":     r["img_id"],
                    "image_path": image_path,
                    "messages":   format_messages_with_image_placeholder(
                        make_caption_user_text("L1", include_datatable=False, sample=r),
                        r["caption_L1"],
                    ),
                })
            if cap_prompt_plus_datatable:
                out.append({
                    "task":       "caption_L1_prompt_plus_datatable",
                    "caption_id": r["caption_id"],
                    "img_id":     r["img_id"],
                    "image_path": image_path,
                    "messages":   format_messages_with_image_placeholder(
                        make_caption_user_text("L1", include_datatable=True, sample=r),
                        r["caption_L1"],
                    ),
                })

        # -- L2L3 captions --
        if do_L2L3:
            if cap_prompt_only:
                out.append({
                    "task":       "caption_L2L3_prompt_only",
                    "caption_id": r["caption_id"],
                    "img_id":     r["img_id"],
                    "image_path": image_path,
                    "messages":   format_messages_with_image_placeholder(
                        make_caption_user_text("L2L3", include_datatable=False, sample=r),
                        r["caption_L2L3"],
                    ),
                })
            if cap_prompt_plus_datatable:
                out.append({
                    "task":       "caption_L2L3_prompt_plus_datatable",
                    "caption_id": r["caption_id"],
                    "img_id":     r["img_id"],
                    "image_path": image_path,
                    "messages":   format_messages_with_image_placeholder(
                        make_caption_user_text("L2L3", include_datatable=True, sample=r),
                        r["caption_L2L3"],
                    ),
                })

        # -- datatable generation --
        if do_tablegen:
            out.append({
                "task":       "datatable_generation",
                "caption_id": r["caption_id"],
                "img_id":     r["img_id"],
                "image_path": image_path,
                "messages":   format_messages_with_image_placeholder(
                    make_tablegen_user_text(),
                    r["datatable"],
                ),
            })

    return train_list, val_list


# ── PyTorch Dataset ───────────────────────────────────────────────────────────

class VisionMessagesDataset(Dataset):
    """
    Wraps a list of task dicts and injects PIL images into the message dicts
    at access time (lazy loading).
    """

    def __init__(self, examples):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex   = self.examples[idx]
        msgs = copy.deepcopy(ex["messages"])
        pil  = Image.open(ex["image_path"]).convert("RGB")

        for m in msgs:
            if m.get("role") != "user":
                continue
            for part in m.get("content", []):
                if part.get("type") == "image":
                    part["image"] = pil

        return {"messages": msgs}
