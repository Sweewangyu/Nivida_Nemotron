"""
Simplified training script for NVIDIA Nemotron Reasoning Challenge.

This is a lightweight alternative to main.py that focuses on the core training loop.
Useful for quick experiments and iterations.
"""

import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.data.data_loader import DataLoader
from src.training.sft_trainer import SFTTrainer, TrainingConfig


def train_simple(
    train_csv: str = "train.csv",
    test_csv: str = "test.csv",
    output_dir: str = "./outputs",
    num_epochs: int = 3,
    batch_size: int = 4,
    learning_rate: float = 2e-4,
    use_augmentation: bool = True,
):
    """
    Simple training function.

    Args:
        train_csv: Path to training CSV
        test_csv: Path to test CSV
        output_dir: Output directory
        num_epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        use_augmentation: Whether to use data augmentation
    """
    print("=" * 80)
    print("Simple Training - NVIDIA Nemotron Reasoning Challenge")
    print("=" * 80)

    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Step 1: Load data
    print("\n[Step 1] Loading data...")
    loader = DataLoader(train_csv, test_csv)
    train_data, val_data = loader.stratified_split()

    # Step 2: Setup configuration
    print("\n[Step 2] Setting up configuration...")
    config = TrainingConfig(
        model_name="nvidia/Nemotron-3-Nano-30B",
        lora_rank=32,
        lora_alpha=64,
        lora_dropout=0.05,
        num_epochs=num_epochs,
        batch_size=batch_size,
        gradient_accumulation_steps=4,
        learning_rate=learning_rate,
        max_length=2048,
        output_dir=output_dir,
        use_curriculum=False,  # Simplified training
        use_augmentation=use_augmentation,
        device="cuda" if __import__("torch").cuda.is_available() else "cpu"
    )

    # Step 3: Initialize and train
    print("\n[Step 3] Training...")
    trainer = SFTTrainer(config)
    trainer.load_model_and_tokenizer()
    trainer.setup_lora()
    trainer.train(train_data, val_data)

    print("\n" + "=" * 80)
    print("Training completed!")
    print(f"Model saved to: {output_dir}/final")
    print("=" * 80)

    return trainer


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Simple training script")
    parser.add_argument("--train_csv", default="train.csv", help="Training CSV path")
    parser.add_argument("--test_csv", default="test.csv", help="Test CSV path")
    parser.add_argument("--output_dir", default="./outputs", help="Output directory")
    parser.add_argument("--num_epochs", type=int, default=3, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--no_augmentation", action="store_false", dest="use_augmentation",
                       help="Disable data augmentation")

    args = parser.parse_args()

    train_simple(
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        output_dir=args.output_dir,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        use_augmentation=args.use_augmentation,
    )
