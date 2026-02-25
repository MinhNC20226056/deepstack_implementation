# inference.py
# Utilities for running generation on dataset samples and inspecting outputs.

import copy
import torch
from unsloth.trainer import UnslothVisionDataCollator


# ── helpers ───────────────────────────────────────────────────────────────────

def _extract_pil_from_messages(sample):
    """
    Extract the PIL image and user text from a sample dict.

    Parameters
    ----------
    sample : dict  {"messages": [...]}

    Returns
    -------
    (PIL.Image.Image | None, str)
    """
    pil       = None
    user_text = ""

    for msg in sample.get("messages", []):
        if msg.get("role") != "user":
            continue
        for part in msg.get("content", []):
            if part.get("type") == "image" and pil is None:
                pil = part.get("image", None)
            if part.get("type") == "text":
                user_text = part.get("text", user_text)

    return pil, user_text


# ── generation ────────────────────────────────────────────────────────────────

def test_generate_on_dataset(
    base_model,
    processor,
    ds,
    idx: int = 0,
    max_new_tokens: int = 512,
    show_image: bool = True,
) -> str:
    """
    Run greedy generation on a single dataset sample and print the result.

    Parameters
    ----------
    base_model     : the patched model (PeftModel wrapper)
    processor      : the Unsloth processor
    ds             : VisionMessagesDataset
    idx            : sample index
    max_new_tokens : maximum new tokens to generate
    show_image     : if True, display the image inline (Jupyter / Kaggle)

    Returns
    -------
    Decoded output string (clean, no special tokens).
    """
    base_model.eval()
    collator = UnslothVisionDataCollator(base_model, processor)

    sample  = ds[idx]
    sample2 = copy.deepcopy(sample)

    pil, user_text = _extract_pil_from_messages(sample2)

    if pil is None:
        print("[WARN] No PIL image found in sample['messages'].")
    else:
        print(f"[IMAGE] mode={getattr(pil, 'mode', None)}  size={getattr(pil, 'size', None)}")
        if show_image:
            try:
                from IPython.display import display
                display(pil)
            except Exception as e:
                print("[WARN] Could not display image inline:", repr(e))

    print("USER:", user_text)

    # Keep only the user turn (no reference answer)
    sample2["messages"] = sample2["messages"][:2]

    batch = collator([sample2])
    for k, v in batch.items():
        if torch.is_tensor(v):
            batch[k] = v.to(base_model.device)

    with torch.no_grad():
        gen_ids = base_model.generate(
            input_ids=batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
            pixel_values=batch.get("pixel_values"),
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    in_len  = batch["input_ids"].shape[1]
    new_ids = gen_ids[0, in_len:]

    print("gen_ids shape:", tuple(gen_ids.shape), "  new_len:", int(new_ids.numel()))

    out     = processor.tokenizer.decode(new_ids, skip_special_tokens=True)
    out_dbg = processor.tokenizer.decode(new_ids, skip_special_tokens=False)

    print("\nGEN (clean):", out)
    print("\nGEN (debug):", out_dbg)
    return out
