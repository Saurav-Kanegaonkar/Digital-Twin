#!/usr/bin/env python3
"""
QLoRA Fine-Tuning: Llama 3.1 8B for Digital Twins
==================================================
Fine-tunes Llama 3.1 8B-Instruct with QLoRA adapters on persona Q&A data.
Trains a shared model across all personas — learns to use persona summaries
to predict individual responses.

Requirements (install on GPU machine):
    pip install torch transformers peft bitsandbytes trl datasets accelerate

Usage:
    # Full training (~2 hours on RTX 4090)
    python scripts/finetune_llama.py

    # Quick smoke test
    python scripts/finetune_llama.py --max_steps 10 --output_dir /tmp/test_adapter

    # Custom config
    python scripts/finetune_llama.py --epochs 2 --lr 1e-4 --lora_r 32
"""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning for digital twins")

    # Model
    parser.add_argument("--model_name", type=str,
                        default="meta-llama/Meta-Llama-3.1-8B-Instruct",
                        help="Base model name or path")
    parser.add_argument("--hf_token", type=str, default=None,
                        help="HuggingFace token (or set HF_TOKEN env var)")

    # Data
    parser.add_argument("--train_file", type=str, default="output/finetune_data/train.jsonl",
                        help="Training data JSONL path")
    parser.add_argument("--val_file", type=str, default="output/finetune_data/val.jsonl",
                        help="Validation data JSONL path")

    # QLoRA config
    parser.add_argument("--lora_r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.05, help="LoRA dropout")

    # Training
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="Per-device batch size")
    parser.add_argument("--grad_accum", type=int, default=4,
                        help="Gradient accumulation steps (effective batch = batch_size × grad_accum)")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--max_seq_length", type=int, default=2048,
                        help="Maximum sequence length (summary ~800 + question ~200 + response ~100)")
    parser.add_argument("--max_steps", type=int, default=-1,
                        help="Max training steps (-1 = use epochs)")
    parser.add_argument("--warmup_ratio", type=float, default=0.03, help="Warmup ratio")
    parser.add_argument("--max_examples", type=int, default=None,
                        help="Max training examples (subsample for faster testing)")

    # Output
    parser.add_argument("--output_dir", type=str, default="output/llama-twin-adapter",
                        help="Directory to save the adapter")
    parser.add_argument("--logging_steps", type=int, default=25, help="Log every N steps")
    parser.add_argument("--save_steps", type=int, default=500, help="Save checkpoint every N steps")
    parser.add_argument("--eval_steps", type=int, default=500, help="Evaluate every N steps")

    args = parser.parse_args()

    # ── Imports (deferred so --help is fast) ──────────────────────────────
    import torch
    from datasets import load_dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        TrainingArguments,
    )
    from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
    from trl import SFTTrainer

    # ── Resolve paths ─────────────────────────────────────────────────────
    train_file = Path(args.train_file)
    val_file = Path(args.val_file)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not train_file.exists():
        print(f"ERROR: Training file not found: {train_file}")
        print("Run prepare_finetune_data.py first.")
        return

    hf_token = args.hf_token or os.environ.get("HF_TOKEN")

    print("=" * 60)
    print("QLoRA FINE-TUNING: Llama 3.1 8B Digital Twins")
    print("=" * 60)
    print(f"Model:           {args.model_name}")
    print(f"Train data:      {train_file}")
    print(f"Val data:        {val_file}")
    print(f"Output:          {output_dir}")
    print(f"LoRA:            r={args.lora_r}, α={args.lora_alpha}, dropout={args.lora_dropout}")
    print(f"Training:        {args.epochs} epochs, batch={args.batch_size}×{args.grad_accum}, lr={args.lr}")
    print(f"Max seq length:  {args.max_seq_length}")
    print(f"Device:          {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"VRAM:            {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB" if torch.cuda.is_available() else "")
    print()

    # ── Load dataset ──────────────────────────────────────────────────────
    print("Loading dataset...")
    data_files = {"train": str(train_file)}
    if val_file.exists():
        data_files["validation"] = str(val_file)

    dataset = load_dataset("json", data_files=data_files)
    
    # Subsample if requested (for faster testing)
    if args.max_examples and len(dataset["train"]) > args.max_examples:
        dataset["train"] = dataset["train"].shuffle(seed=42).select(range(args.max_examples))
        if "validation" in dataset and len(dataset["validation"]) > args.max_examples // 4:
            dataset["validation"] = dataset["validation"].shuffle(seed=42).select(range(args.max_examples // 4))
    
    print(f"  Train: {len(dataset['train'])} examples")
    if "validation" in dataset:
        print(f"  Val:   {len(dataset['validation'])} examples")

    # ── Quantization config ───────────────────────────────────────────────
    print("\nLoading model with 4-bit quantization...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    # ── Load model + tokenizer ────────────────────────────────────────────
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        token=hf_token,
    )
    model.config.use_cache = False  # Required for gradient checkpointing

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        token=hf_token,
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print(f"  Model loaded: {model.num_parameters() / 1e9:.1f}B params")

    # ── Prepare model for QLoRA ───────────────────────────────────────────
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )

    model = get_peft_model(model, lora_config)
    trainable, total = model.get_nb_trainable_parameters()
    print(f"  Trainable params: {trainable / 1e6:.1f}M / {total / 1e6:.1f}M "
          f"({100 * trainable / total:.2f}%)")

    # ── Training arguments ────────────────────────────────────────────────
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        weight_decay=0.01,
        optim="paged_adamw_8bit",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_strategy="steps" if val_file.exists() else "no",
        eval_steps=args.eval_steps if val_file.exists() else None,
        save_total_limit=3,
        load_best_model_at_end=val_file.exists(),
        report_to="none",
        dataloader_num_workers=4,
        remove_unused_columns=True,
        seed=42,
    )

    # ── Trainer ───────────────────────────────────────────────────────────
    print("\nInitializing trainer...")
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset.get("validation"),
        tokenizer=tokenizer,
        max_seq_length=args.max_seq_length,
        formatting_func=formatting_func,
        packing=False,  # Don't pack — each example is meaningful on its own
    )

    # ── Train ─────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("TRAINING STARTED")
    print("=" * 60)

    train_result = trainer.train()

    # ── Save ──────────────────────────────────────────────────────────────
    print("\nSaving adapter...")
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # Save training metrics
    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()

    print(f"\n{'=' * 60}")
    print("TRAINING COMPLETE")
    print(f"{'=' * 60}")
    print(f"Adapter saved to: {output_dir}")
    print(f"Train loss:       {metrics.get('train_loss', 'N/A')}")
    print(f"Train runtime:    {metrics.get('train_runtime', 0) / 3600:.1f} hours")
    print(f"Train samples/s:  {metrics.get('train_samples_per_second', 0):.1f}")

    if val_file.exists():
        print("\nRunning final evaluation...")
        eval_metrics = trainer.evaluate()
        print(f"Val loss: {eval_metrics.get('eval_loss', 'N/A')}")
        trainer.log_metrics("eval", eval_metrics)
        trainer.save_metrics("eval", eval_metrics)
    
    train_result = trainer.train()
    
    # Save the adapter
    trainer.model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Adapter saved to {args.output_dir}")


def formatting_func(example):
    texts = []
    for messages in example["messages"]:
        text = ""
        for msg in messages:
            if msg["role"] == "system":
                text += f"<|system|>\n{msg['content']}\n"
            elif msg["role"] == "user":
                text += f"<|user|>\n{msg['content']}\n"
            elif msg["role"] == "assistant":
                text += f"<|assistant|>\n{msg['content']}\n"
        texts.append(text)
    return texts



if __name__ == "__main__":
    main()