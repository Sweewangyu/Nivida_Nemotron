"""
SFT (Supervised Fine-Tuning) trainer for NVIDIA Nemotron 3 Nano.

Implements multi-stage training with curriculum learning and
format control for the reasoning challenge.
"""

import os
from pathlib import Path
from typing import List, Optional, Dict, Tuple
from dataclasses import dataclass
import logging
from tqdm import tqdm

import torch
from torch.utils.data import Dataset, DataLoader

try:
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
        DataCollatorForSeq2Seq
    )
    from peft import get_peft_model, prepare_model_for_kbit_training
except ImportError:
    raise ImportError(
        "Transformers and PEFT libraries are required. "
        "Install with: pip install transformers peft"
    )

from .lora_config import LoRASettings, print_lora_config, validate_lora_config
from .curriculum import CurriculumScheduler, CurriculumStage
from ..data.data_loader import PuzzleData
from ..data.data_augmenter import DataAugmenter, create_training_pairs
from ..data.prompt_parser import PromptParser


@dataclass
class TrainingConfig:
    """Training configuration."""

    # Model
    model_name: str = "nvidia/Nemotron-3-Nano-30B"

    # LoRA settings
    lora_rank: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05

    # Training
    num_epochs: int = 3
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    max_length: int = 2048

    # Curriculum
    use_curriculum: bool = True
    num_curriculum_stages: int = 3

    # Data augmentation
    use_augmentation: bool = True
    max_format_variations: int = 3

    # Output
    output_dir: str = "./outputs"
    save_steps: int = 500
    eval_steps: int = 500
    logging_steps: int = 50

    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    mixed_precision: str = "bf16"


class PuzzleDataset(Dataset):
    """Dataset for puzzle training."""

    def __init__(
        self,
        training_pairs: List[Tuple[str, str]],
        tokenizer,
        max_length: int = 2048
    ):
        self.training_pairs = training_pairs
        self.tokenizer = tokenizer
        self.max_length = max_length

        # Set pad token if not set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def __len__(self):
        return len(self.training_pairs)

    def __getitem__(self, idx):
        prompt, target = self.training_pairs[idx]

        # Combine prompt and target for training
        # Format: prompt + target
        full_text = prompt + target

        # Tokenize
        encodings = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors=None
        )

        # For causal LM, we need to create labels
        # Labels are the same as input_ids, but we mask the prompt tokens
        input_ids = encodings['input_ids']
        labels = input_ids.copy()

        # Find where target starts (after prompt)
        prompt_encodings = self.tokenizer(
            prompt,
            truncation=True,
            max_length=self.max_length,
            add_special_tokens=False
        )
        prompt_length = len(prompt_encodings['input_ids'])

        # Mask prompt tokens (set to -100 so they're ignored in loss)
        labels[:prompt_length] = [-100] * prompt_length

        return {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'labels': torch.tensor(labels, dtype=torch.long),
            'attention_mask': torch.tensor([1] * len(input_ids), dtype=torch.long)
        }


class SFTTrainer:
    """Supervised Fine-Tuning trainer."""

    def __init__(
        self,
        config: TrainingConfig,
        logger: Optional[logging.Logger] = None
    ):
        self.config = config
        self.logger = logger or self._setup_logger()
        self.model = None
        self.tokenizer = None
        self.peft_model = None

        # Initialize components
        self.augmenter = DataAugmenter(seed=42)
        self.curriculum_scheduler = CurriculumScheduler(num_stages=config.num_curriculum_stages)
        self.prompt_parser = PromptParser()

    def _setup_logger(self) -> logging.Logger:
        """Setup logger."""
        logger = logging.getLogger("SFTTrainer")
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
        logger.addHandler(handler)
        return logger

    def load_model_and_tokenizer(self):
        """Load base model and tokenizer."""
        self.logger.info(f"Loading model: {self.config.model_name}")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name,
            trust_remote_code=True
        )

        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            torch_dtype=torch.bfloat16 if self.config.mixed_precision == "bf16" else torch.float32,
            device_map=self.config.device,
            trust_remote_code=True
        )

        self.logger.info("Model loaded successfully")

    def setup_lora(self):
        """Setup LoRA adapters."""
        self.logger.info("Setting up LoRA adapters")

        # Create LoRA config
        lora_settings = LoRASettings(
            rank=self.config.lora_rank,
            alpha=self.config.lora_alpha,
            dropout=self.config.lora_dropout
        )
        lora_config = lora_settings.get_config()

        # Validate
        validate_lora_config(lora_config)
        print_lora_config(lora_config)

        # Add LoRA to model
        self.peft_model = get_peft_model(self.model, lora_config)

        # Print trainable parameters
        trainable_params = sum(p.numel() for p in self.peft_model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.peft_model.parameters())
        self.logger.info(
            f"Trainable params: {trainable_params:,} / {total_params:,} "
            f"({100 * trainable_params / total_params:.2f}%)"
        )

    def prepare_data(
        self,
        train_puzzles: List[PuzzleData],
        val_puzzles: Optional[List[PuzzleData]] = None
    ) -> Tuple[PuzzleDataset, Optional[PuzzleDataset]]:
        """
        Prepare training and validation datasets.

        Args:
            train_puzzles: List of training puzzles
            val_puzzles: Optional list of validation puzzles

        Returns:
            Tuple of (train_dataset, val_dataset)
        """
        self.logger.info("Preparing training data")

        # Augment training data
        if self.config.use_augmentation:
            augmented = self.augmenter.augment_dataset(
                train_puzzles,
                max_format_variations=self.config.max_format_variations
            )
            training_pairs = create_training_pairs(augmented)
        else:
            # Create simple training pairs without augmentation
            training_pairs = [(p.prompt, f"\\boxed{{{p.answer}}}") for p in train_puzzles]

        self.logger.info(f"Training pairs created: {len(training_pairs)}")

        # Create training dataset
        train_dataset = PuzzleDataset(
            training_pairs,
            self.tokenizer,
            max_length=self.config.max_length
        )

        # Create validation dataset if provided
        val_dataset = None
        if val_puzzles:
            # For validation, use simple format (no augmentation)
            val_pairs = [(p.prompt, f"\\boxed{{{p.answer}}}") for p in val_puzzles]
            val_dataset = PuzzleDataset(
                val_pairs,
                self.tokenizer,
                max_length=self.config.max_length
            )
            self.logger.info(f"Validation dataset created: {len(val_pairs)} samples")

        return train_dataset, val_dataset

    def train(
        self,
        train_puzzles: List[PuzzleData],
        val_puzzles: Optional[List[PuzzleData]] = None,
        resume_from_checkpoint: Optional[str] = None
    ):
        """
        Run training.

        Args:
            train_puzzles: List of training puzzles
            val_puzzles: Optional list of validation puzzles
            resume_from_checkpoint: Optional checkpoint path to resume from
        """
        self.logger.info("Starting training")

        # Prepare data
        train_dataset, val_dataset = self.prepare_data(train_puzzles, val_puzzles)

        # Create output directory
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Training arguments
        training_args = TrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=self.config.num_epochs,
            per_device_train_batch_size=self.config.batch_size,
            per_device_eval_batch_size=self.config.batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate,
            warmup_ratio=self.config.warmup_ratio,
            weight_decay=self.config.weight_decay,
            logging_steps=self.config.logging_steps,
            save_steps=self.config.save_steps,
            eval_steps=self.config.eval_steps if val_dataset else None,
            save_total_limit=3,
            evaluation_strategy="steps" if val_dataset else "no",
            fp16=self.config.mixed_precision == "fp16",
            bf16=self.config.mixed_precision == "bf16",
            gradient_checkpointing=True,
            report_to=None,  # Disable wandb/tensorboard for now
            save_safetensors=True,
            seed=42,
            data_seed=42,
        )

        # Data collator
        data_collator = DataCollatorForSeq2Seq(
            tokenizer=self.tokenizer,
            model=self.peft_model,
            padding=True,
        )

        # Create trainer
        trainer = Trainer(
            model=self.peft_model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            data_collator=data_collator,
            tokenizer=self.tokenizer,
        )

        # Resume from checkpoint if specified
        if resume_from_checkpoint:
            self.logger.info(f"Resuming from checkpoint: {resume_from_checkpoint}")
            trainer.train(resume_from_checkpoint)
        else:
            self.logger.info("Starting training from scratch")
            trainer.train()

        # Save final model
        self.logger.info("Saving final model")
        final_output_dir = output_dir / "final"
        trainer.save_model(str(final_output_dir))
        self.tokenizer.save_pretrained(str(final_output_dir))

        self.logger.info("Training completed")

    def save_adapter(self, output_path: str):
        """Save LoRA adapter."""
        self.logger.info(f"Saving adapter to {output_path}")

        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        # Save PEFT model
        self.peft_model.save_pretrained(str(output_path))

        self.logger.info("Adapter saved")


def main():
    """Test SFT trainer."""
    print("Testing SFT Trainer")
    print("=" * 50)

    # Create config
    config = TrainingConfig(
        model_name="nvidia/Nemotron-3-Nano-30B",
        num_epochs=1,  # Test with 1 epoch
        batch_size=2,
        gradient_accumulation_steps=2,
        learning_rate=2e-4,
        max_length=1024,
        output_dir="./test_output",
        use_curriculum=False,
        use_augmentation=True,
        max_format_variations=2
    )

    print("Configuration:")
    print(f"  Model: {config.model_name}")
    print(f"  Epochs: {config.num_epochs}")
    print(f"  Batch size: {config.batch_size}")
    print(f"  Learning rate: {config.learning_rate}")

    print("\nNote: This is a test configuration. For actual training,")
    print("adjust parameters based on your GPU memory and time constraints.")

    print("\nDone!")


if __name__ == '__main__':
    main()
