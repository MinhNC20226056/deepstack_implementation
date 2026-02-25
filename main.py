# main.py
# Entry point: loads model, builds datasets, patches for DeepStack,
# and runs fine-tuning.

# ── 1. Model loading ──────────────────────────────────────────────────────────
from model_setup import load_model, load_deepstack_weights, freeze_except_deepstack

CKPT = "/kaggle/input/notebooks/nguyencongminh/gemma3-deepstack/outputs/checkpoint-2500"

base_model, processor = load_model(ckpt=CKPT)
if CKPT:
    load_deepstack_weights(base_model, ckpt=CKPT)
freeze_except_deepstack(base_model)

# ── 2. DeepStack forward-pass patch ──────────────────────────────────────────
from deepstack_patch import patch_deepstack_generate

base_model = patch_deepstack_generate(base_model)

# ── 3. Dataset construction ───────────────────────────────────────────────────
from dataset import load_vistext_json, build_multitask_sft_lists, VisionMessagesDataset

TRAIN_JSON  = "/kaggle/input/datasets/ducdepzaixyz/vistext-dataset/data_train.json"
VAL_JSON    = "/kaggle/input/datasets/ducdepzaixyz/vistext-dataset/data_validation.json"
IMAGE_ROOT  = "/kaggle/input/datasets/ducdepzaixyz/vistext-dataset/images"

train_records = load_vistext_json(TRAIN_JSON)
val_records   = load_vistext_json(VAL_JSON)

DATASET_KWARGS = dict(
    do_L1=True,
    do_L2L3=True,
    cap_prompt_only=True,
    cap_prompt_plus_datatable=False,
    do_tablegen=True,
)

train_data, _ = build_multitask_sft_lists(train_records, IMAGE_ROOT, **DATASET_KWARGS)
_, val_data   = build_multitask_sft_lists(val_records,   IMAGE_ROOT, **DATASET_KWARGS)

train_ds = VisionMessagesDataset(train_data)
val_ds   = VisionMessagesDataset(val_data)

print(f"Train samples: {len(train_ds)}  |  Val samples: {len(val_ds)}")

# ── 4. (Optional) quick sanity generation before training ────────────────────
# from inference import test_generate_on_dataset
# test_generate_on_dataset(base_model, processor, val_ds, idx=0)

# ── 5. Build trainer and run training ─────────────────────────────────────────
from train import build_trainer, run_training, clear_gpu_memory

clear_gpu_memory()
trainer = build_trainer(base_model, processor, train_ds, val_ds, output_dir="outputs")

print("Trainable parameters:")
trainable = [(n, p) for n, p in base_model.named_parameters() if p.requires_grad]
print(f"  count: {len(trainable)}")
print("  names:", [n for n, _ in trainable])

run_training(trainer, resume_from_checkpoint=CKPT if CKPT else None)
