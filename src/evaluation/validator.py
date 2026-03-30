"""
Validation pipeline for model evaluation.

Provides comprehensive validation including stratified validation,
error analysis, and submission readiness checks.
"""

from typing import List, Dict, Optional, Tuple
from pathlib import Path
import json
from dataclasses import dataclass, asdict

import torch
from tqdm import tqdm

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
except ImportError:
    raise ImportError(
        "Transformers and PEFT libraries are required. "
        "Install with: pip install transformers peft"
    )

from ..data.data_loader import PuzzleData, DataLoader
from ..evaluation.metrics import MetricsCalculator, EvaluationResult


@dataclass
class ValidationResult:
    """Result of validation run."""
    validation_set: str
    accuracy: float
    boxed_compliance_rate: float
    total_samples: int
    correct_answers: int
    errors: List[str]

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return asdict(self)


class ModelValidator:
    """Validate model performance on validation set."""

    def __init__(
        self,
        model_path: str,
        base_model: str = "nvidia/Nemotron-3-Nano-30B",
        device: str = "cuda"
    ):
        self.model_path = Path(model_path)
        self.base_model = base_model
        self.device = device
        self.model = None
        self.tokenizer = None
        self.metrics_calculator = MetricsCalculator()

    def load_model(self):
        """Load model with LoRA adapter."""
        print(f"Loading base model: {self.base_model}")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_model,
            trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load base model
        base_model = AutoModelForCausalLM.from_pretrained(
            self.base_model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True
        )

        # Load LoRA adapter
        print(f"Loading LoRA adapter from: {self.model_path}")
        self.model = PeftModel.from_pretrained(
            base_model,
            str(self.model_path),
            torch_dtype=torch.bfloat16
        )
        self.model.eval()

        print("Model loaded successfully")

    def generate_output(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0
    ) -> str:
        """
        Generate output for a prompt.

        Args:
            prompt: Input prompt
            max_new_tokens: Maximum new tokens to generate
            temperature: Sampling temperature (0 = deterministic)
            top_p: Nucleus sampling parameter

        Returns:
            Generated output
        """
        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512  # Competition constraint
        ).to(self.device)

        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=False if temperature == 0.0 else True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        # Decode
        generated_text = self.tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        )

        return generated_text

    def validate(
        self,
        puzzles: List[PuzzleData],
        batch_size: int = 4,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0
    ) -> ValidationResult:
        """
        Validate model on a set of puzzles.

        Args:
            puzzles: List of puzzles to validate on
            batch_size: Batch size for processing (not used, sequential for now)
            max_new_tokens: Maximum tokens to generate
            temperature: Generation temperature
            top_p: Nucleus sampling parameter

        Returns:
            ValidationResult
        """
        print(f"\nValidating on {len(puzzles)} puzzles...")
        print(f"Parameters: max_new_tokens={max_new_tokens}, temperature={temperature}, top_p={top_p}")

        outputs = []
        ground_truths = []

        # Process each puzzle
        for puzzle in tqdm(puzzles, desc="Generating outputs"):
            output = self.generate_output(
                puzzle.prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p
            )
            outputs.append(output)
            ground_truths.append(puzzle.answer)

        # Calculate metrics
        result = self.metrics_calculator.calculate(outputs, ground_truths)
        self.metrics_calculator.print_results(result, verbose=True)

        # Create validation result
        validation_result = ValidationResult(
            validation_set=f"{len(puzzles)}_samples",
            accuracy=result.accuracy,
            boxed_compliance_rate=result.boxed_compliance_rate,
            total_samples=result.total_samples,
            correct_answers=result.correct_answers,
            errors=result.errors
        )

        return validation_result

    def validate_by_type(
        self,
        puzzles: List[PuzzleData],
        **kwargs
    ) -> Dict[str, ValidationResult]:
        """
        Validate grouped by answer type.

        Args:
            puzzles: List of puzzles
            **kwargs: Additional arguments for validate()

        Returns:
            Dict mapping answer type to ValidationResult
        """
        # Group by answer type
        type_groups = {}
        for puzzle in puzzles:
            atype = puzzle.get_answer_type()
            if atype not in type_groups:
                type_groups[atype] = []
            type_groups[atype].append(puzzle)

        # Validate each type
        results = {}
        for atype, type_puzzles in type_groups.items():
            print(f"\n{'='*60}")
            print(f"Validating answer type: {atype} ({len(type_puzzles)} samples)")
            print(f"{'='*60}")
            results[atype] = self.validate(type_puzzles, **kwargs)

        return results

    def save_validation_results(
        self,
        results: Dict[str, ValidationResult],
        output_path: str = "validation_results.json"
    ):
        """Save validation results to JSON."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Convert to serializable format
        serializable_results = {}
        for key, value in results.items():
            serializable_results[key] = value.to_dict()

        with open(output_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)

        print(f"\nValidation results saved to: {output_path}")


def check_submission_readiness(
    adapter_path: str,
    validation_accuracy: float,
    boxed_compliance: float,
    min_accuracy: float = 0.80,
    min_boxed_compliance: float = 1.0
) -> Tuple[bool, List[str]]:
    """
    Check if model is ready for submission.

    Args:
        adapter_path: Path to LoRA adapter
        validation_accuracy: Validation accuracy
        boxed_compliance: Boxed compliance rate
        min_accuracy: Minimum required accuracy
        min_boxed_compliance: Minimum required boxed compliance (should be 1.0)

    Returns:
        Tuple of (is_ready, list of issues)
    """
    issues = []

    # Check boxed compliance (most critical)
    if boxed_compliance < min_boxed_compliance:
        issues.append(
            f"Boxed compliance ({boxed_compliance*100:.2f}%) is below "
            f"required {min_boxed_compliance*100:.2f}%. "
            "Fix this before submission - it's the most critical metric!"
        )

    # Check accuracy
    if validation_accuracy < min_accuracy:
        issues.append(
            f"Validation accuracy ({validation_accuracy*100:.2f}%) is below "
            f"target {min_accuracy*100:.2f}%. Consider more training or synthetic data."
        )

    # Check adapter path
    adapter_path = Path(adapter_path)
    if not (adapter_path / "adapter_model.safetensors").exists():
        issues.append("adapter_model.safetensors not found in adapter directory")
    if not (adapter_path / "adapter_config.json").exists():
        issues.append("adapter_config.json not found in adapter directory")

    is_ready = len(issues) == 0

    return is_ready, issues


def main():
    """Test model validator."""
    print("Testing Model Validator")
    print("=" * 50)

    # Note: This is a test configuration
    # For actual validation, provide real model and data paths

    print("\nThis module requires:")
    print("  1. A trained LoRA adapter")
    print("  2. Validation data")
    print("\nExample usage:")
    print("""
    from src.evaluation.validator import ModelValidator
    from src.data.data_loader import DataLoader

    # Load data
    loader = DataLoader('train.csv', 'test.csv')
    train_data, val_data = loader.stratified_split()

    # Validate
    validator = ModelValidator(
        model_path='./outputs/final',
        base_model='nvidia/Nemotron-3-Nano-30B'
    )
    validator.load_model()
    result = validator.validate(val_data)

    # Check readiness
    is_ready, issues = check_submission_readiness(
        './outputs/final',
        result.accuracy,
        result.boxed_compliance_rate
    )
    """)

    print("\nDone!")


if __name__ == '__main__':
    main()
