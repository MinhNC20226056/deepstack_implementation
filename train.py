# train.py
# Training setup: SFTTrainer configuration, DeepStack checkpoint callback,
# and the main training loop.

import os
import gc
import traceback
import torch
from transformers import TrainerCallback
from unsloth import FastVisionModel
from unsloth.trainer import UnslothVisionDataCollator
from trl import SFTTrainer, SFTConfig


# ── helper ───────────────────────────────────────────────────────────────────

def _get_core(model):
    """Unwrap Peft/Unsloth -> HF -> multimodal core."""
    hf = (
        model.base_model.model
        if hasattr(model, "base_model") and hasattr(model.base_model, "model")
        else model
    )
    return hf.model if hasattr(hf, "model") else hf


# ── callback ──────────────────────────────────────────────────────────────────

class SaveDeepStackCallback(TrainerCallback):
    """Save DeepStack projector weights alongside each HF checkpoint."""

    def on_save(self, args, state, control, **kwargs):
        model = kwargs["model"]
        core  = _get_core(model)

        if not hasattr(core, "deepstack_projectors"):
            print("[SaveDeepStackCallback] deepstack_projectors not found; skip saving.")
            return control

        ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        os.makedirs(ckpt_dir, exist_ok=True)

        torch.save(
            core.deepstack_projectors.state_dict(),
            os.path.join(ckpt_dir, "deepstack_projectors.pt"),
        )
        print(f"[SaveDeepStackCallback] Saved deepstack_projectors.pt -> {ckpt_dir}")
        return control


# ── collator ──────────────────────────────────────────────────────────────────

def build_collator(base_model, processor):
    """Build the vision data collator (responses-only loss)."""
    return UnslothVisionDataCollator(
        base_model,
        processor,
        train_on_responses_only=True,
        instruction_part="<start_of_turn>user\n",
        response_part="<start_of_turn>model\n",
        completion_only_loss=True,
    )


# ── trainer factory ───────────────────────────────────────────────────────────

def build_trainer(base_model, processor, train_ds, val_ds, output_dir="outputs"):
    """Construct and return a TRL SFTTrainer."""
    FastVisionModel.for_training(base_model)
    collator = build_collator(base_model, processor)

    trainer = SFTTrainer(
        model=base_model,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        args=SFTConfig(
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            max_steps=3000,
            logging_steps=10,
            save_strategy="steps",
            optim="adamw_8bit",
            warmup_steps=5,
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            seed=3407,
            output_dir=output_dir,
            report_to="none",
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
            remove_unused_columns=False,
            packing=False,
            max_length=512,
            fp16=False,
            bf16=False,
            gradient_checkpointing=True,
        ),
    )

    trainer.add_callback(SaveDeepStackCallback())
    return trainer


# ── memory utilities ──────────────────────────────────────────────────────────

def clear_gpu_memory():
    """Free CUDA memory and print current allocation."""
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    torch.cuda.empty_cache()
    gc.collect()
    print(f"GPU Memory Allocated : {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB")
    print(f"GPU Memory Reserved  : {torch.cuda.memory_reserved(0)  / 1024**3:.2f} GB")


# ── training entry point ──────────────────────────────────────────────────────

def run_training(trainer, resume_from_checkpoint=None):
    """Run the training loop with basic error reporting."""
    try:
        trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    except Exception:
        print("Error occurred while training:")
        traceback.print_exc()
