"""
Main entry point for NVIDIA Nemotron Reasoning Challenge training.

This script orchestrates the entire training pipeline:
1. Load and prepare data
2. Train LoRA adapter with multi-stage SFT
3. Validate performance
4. Package submission
"""

import os
import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.data.data_loader import DataLoader
from src.training.sft_trainer import SFTTrainer, TrainingConfig
from src.evaluation.validator import ModelValidator, check_submission_readiness
from src.submission.packager import SubmissionPackager


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate model for NVIDIA Nemotron Reasoning Challenge"
    )

    # Data arguments
    parser.add_argument(
        "--train_csv",
        type=str,
        default="train.csv",
        help="Path to training CSV file"
    )
    parser.add_argument(
        "--test_csv",
        type=str,
        default="test.csv",
        help="Path to test CSV file"
    )

    # Model arguments
    parser.add_argument(
        "--model_name",
        type=str,
        default="nvidia/Nemotron-3-Nano-30B",
        help="Base model name or path"
    )

    # Training arguments
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./outputs",
        help="Output directory for model and logs"
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=3,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Batch size per device"
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=4,
        help="Gradient accumulation steps"
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=2e-4,
        help="Learning rate"
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=2048,
        help="Maximum sequence length"
    )

    # LoRA arguments
    parser.add_argument(
        "--lora_rank",
        type=int,
        default=32,
        help="LoRA rank (max 32)"
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=64,
        help="LoRA alpha"
    )
    parser.add_argument(
        "--lora_dropout",
        type=float,
        default=0.05,
        help="LoRA dropout"
    )

    # Data augmentation
    parser.add_argument(
        "--use_augmentation",
        action="store_true",
        default=True,
        help="Use data augmentation"
    )
    parser.add_argument(
        "--no_augmentation",
        action="store_false",
        dest="use_augmentation",
        help="Disable data augmentation"
    )

    # Curriculum learning
    parser.add_argument(
        "--use_curriculum",
        action="store_true",
        default=True,
        help="Use curriculum learning"
    )
    parser.add_argument(
        "--no_curriculum",
        action="store_false",
        dest="use_curriculum",
        help="Disable curriculum learning"
    )

    # Device
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use (cuda/cpu)"
    )

    # Submission
    parser.add_argument(
        "--create_submission",
        action="store_true",
        help="Create submission.zip after training"
    )
    parser.add_argument(
        "--submission_path",
        type=str,
        default="submission.zip",
        help="Path for submission.zip"
    )

    # Validation
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Run validation after training"
    )

    return parser.parse_args()


def main():
    """Main training pipeline."""
    args = parse_args()

    print("=" * 80)
    print("NVIDIA Nemotron Reasoning Challenge - Training Pipeline")
    print("=" * 80)

    # Print configuration
    print("\nConfiguration:")
    print(f"  Model: {args.model_name}")
    print(f"  Training epochs: {args.num_epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Gradient accumulation: {args.gradient_accumulation_steps}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  LoRA rank: {args.lora_rank}")
    print(f"  LoRA alpha: {args.lora_alpha}")
    print(f"  Data augmentation: {args.use_augmentation}")
    print(f"  Curriculum learning: {args.use_curriculum}")
    print(f"  Device: {args.device}")
    print(f"  Output directory: {args.output_dir}")
    print("=" * 80)

    # Step 1: Load and prepare data
    print("\n[Step 1] Loading and preparing data...")
    loader = DataLoader(args.train_csv, args.test_csv)

    # Split data
    train_data, val_data = loader.stratified_split(
        train_ratio=0.9,
        random_seed=42
    )

    # Step 2: Create training configuration
    print("\n[Step 2] Setting up training configuration...")
    config = TrainingConfig(
        model_name=args.model_name,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        output_dir=args.output_dir,
        use_curriculum=args.use_curriculum,
        use_augmentation=args.use_augmentation,
        device=args.device
    )

    # Step 3: Initialize trainer
    print("\n[Step 3] Initializing trainer...")
    trainer = SFTTrainer(config)
    trainer.load_model_and_tokenizer()
    trainer.setup_lora()

    # Step 4: Train
    print("\n[Step 4] Training model...")
    trainer.train(train_data, val_data)

    # Step 5: Validate (if requested)
    if args.validate:
        print("\n[Step 5] Validating model...")
        final_adapter_path = Path(args.output_dir) / "final"

        validator = ModelValidator(
            model_path=str(final_adapter_path),
            base_model=args.model_name,
            device=args.device
        )

        validator.load_model()
        result = validator.validate(val_data)

        # Check submission readiness
        is_ready, issues = check_submission_readiness(
            str(final_adapter_path),
            result.accuracy,
            result.boxed_compliance_rate
        )

        print("\nSubmission Readiness Check:")
        if is_ready:
            print("  ✓ Model is ready for submission!")
        else:
            print("  ✗ Model is NOT ready for submission:")
            for issue in issues:
                print(f"    - {issue}")

    # Step 6: Create submission (if requested)
    if args.create_submission:
        print("\n[Step 6] Creating submission.zip...")
        final_adapter_path = Path(args.output_dir) / "final"

        packager = SubmissionPackager(
            adapter_path=str(final_adapter_path),
            output_path=args.submission_path
        )

        submission_path = packager.create_submission()

        # Verify submission
        packager.verify_submission(submission_path)

    print("\n" + "=" * 80)
    print("Training pipeline completed!")
    print("=" * 80)


if __name__ == "__main__":
    main()
