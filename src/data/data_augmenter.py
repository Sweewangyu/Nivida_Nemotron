"""
Data augmenter for creating robust training data.

Performs light augmentation for format robustness and creates
training samples with different natural language wrappers.
"""

import re
from typing import List, Tuple
import random
from dataclasses import dataclass

from .data_loader import PuzzleData


@dataclass
class AugmentedSample:
    """An augmented training sample."""
    prompt: str
    target: str
    augmentation_type: str

    def get_format_tokens(self) -> int:
        """Estimate format token count."""
        return len(self.prompt.split()) + len(self.target.split())


class DataAugmenter:
    """Augment training data for robust format compliance."""

    def __init__(self, seed: int = 42):
        random.seed(seed)

        # Different natural language wrappers for the same answer
        self.answer_prefixes = [
            "The answer is ",
            "The result is ",
            "The solution is ",
            "The output is ",
            "Therefore, the answer is ",
            "Hence, the answer is ",
        ]

        self.answer_prefixes_without_box = [
            "The answer is",
            "The result is",
            "The solution is",
            "Therefore,",
        ]

    def normalize_whitespace(self, text: str) -> str:
        """
        Normalize whitespace in text for robustness.

        Args:
            text: Input text

        Returns:
            Text with normalized whitespace
        """
        # Replace multiple spaces with single space
        text = re.sub(r' +', ' ', text)

        # Replace multiple newlines with double newline
        text = re.sub(r'\n+', '\n\n', text)

        # Trim leading/trailing whitespace
        text = text.strip()

        return text

    def normalize_symbols(self, text: str) -> str:
        """
        Normalize mathematical symbols for consistency.

        Args:
            text: Input text

        Returns:
            Text with normalized symbols
        """
        # Ensure proper spacing around mathematical operators
        text = re.sub(r'(\d)\.(\d)', r'\1 . \2', text)

        return text

    def light_augment(self, puzzle: PuzzleData) -> List[AugmentedSample]:
        """
        Apply light augmentation to a puzzle.

        Focuses on whitespace and symbol normalization.

        Args:
            puzzle: Original puzzle data

        Returns:
            List of augmented samples
        """
        samples = []

        # Normalized prompt
        normalized_prompt = self.normalize_whitespace(puzzle.prompt)

        # Create sample with original answer in boxed format
        samples.append(AugmentedSample(
            prompt=normalized_prompt,
            target=f"\\boxed{{{puzzle.answer}}}",
            augmentation_type="normalized"
        ))

        # Create sample with reasoning + boxed answer
        samples.append(AugmentedSample(
            prompt=normalized_prompt,
            target=f"Analyzing the pattern... \\boxed{{{puzzle.answer}}}",
            augmentation_type="reasoning+boxed"
        ))

        return samples

    def format_augment(self, puzzle: PuzzleData) -> List[AugmentedSample]:
        """
        Create augmentations with different format variations.

        Ensures the model learns to output answers in \\boxed{} format
        regardless of how the answer is introduced in natural language.

        Args:
            puzzle: Original puzzle data

        Returns:
            List of format-augmented samples
        """
        samples = []
        prompt = self.normalize_whitespace(puzzle.prompt)

        # Different natural language wrappers, all ending with \\boxed{}
        for prefix in self.answer_prefixes:
            samples.append(AugmentedSample(
                prompt=prompt,
                target=f"{prefix}\\boxed{{{puzzle.answer}}}",
                augmentation_type=f"format_wrapper_{prefix}"
            ))

        # Variation with colon
        samples.append(AugmentedSample(
            prompt=prompt,
            target=f"Answer: \\boxed{{{puzzle.answer}}}",
            augmentation_type="format_colon"
        ))

        # Variation without any prefix (just boxed)
        samples.append(AugmentedSample(
            prompt=prompt,
            target=f"\\boxed{{{puzzle.answer}}}",
            augmentation_type="format_bare"
        ))

        # Variation with short reasoning
        samples.append(AugmentedSample(
            prompt=prompt,
            target=f"Pattern identified. \\boxed{{{puzzle.answer}}}",
            augmentation_type="format_short_reasoning"
        ))

        return samples

    def negative_augment(self, puzzle: PuzzleData) -> List[AugmentedSample]:
        """
        Create negative examples for the model to avoid.

        These show what NOT to do - models should learn to always use \\boxed{}.

        Args:
            puzzle: Original puzzle data

        Returns:
            List of negative augmented samples
        """
        samples = []
        prompt = self.normalize_whitespace(puzzle.prompt)

        # Examples without \\boxed{} (bad format)
        for prefix in self.answer_prefixes_without_box:
            samples.append(AugmentedSample(
                prompt=prompt,
                target=f"{prefix} {puzzle.answer}",
                augmentation_type=f"negative_no_box_{prefix}"
            ))

        return samples

    def augment_dataset(
        self,
        puzzles: List[PuzzleData],
        max_format_variations: int = 3,
        include_negative: bool = False
    ) -> List[AugmentedSample]:
        """
        Augment an entire dataset.

        Args:
            puzzles: List of puzzle data
            max_format_variations: Max number of format variations per puzzle
            include_negative: Whether to include negative examples

        Returns:
            List of all augmented samples
        """
        all_samples = []

        for puzzle in puzzles:
            # Add base normalized sample
            all_samples.extend(self.light_augment(puzzle))

            # Add format variations
            format_samples = self.format_augment(puzzle)
            if len(format_samples) > max_format_variations:
                format_samples = random.sample(format_samples, max_format_variations)
            all_samples.extend(format_samples)

            # Optionally add negative examples (for contrastive learning)
            if include_negative:
                # Add a few negative examples per puzzle
                neg_samples = self.negative_augment(puzzle)
                all_samples.extend(neg_samples[:1])  # Just 1 per puzzle

        random.shuffle(all_samples)

        print(f"Original puzzles: {len(puzzles)}")
        print(f"Total augmented samples: {len(all_samples)}")
        print(f"Augmentation ratio: {len(all_samples) / len(puzzles):.1f}x")

        # Count augmentation types
        aug_types = {}
        for sample in all_samples:
            atype = sample.augmentation_type
            aug_types[atype] = aug_types.get(atype, 0) + 1

        print(f"\nAugmentation type distribution (top 10):")
        for atype, count in sorted(aug_types.items(), key=lambda x: x[1], reverse=True)[:10]:
            print(f"  {atype}: {count}")

        return all_samples


def create_training_pairs(
    samples: List[AugmentedSample],
    include_negatives: bool = False
) -> List[Tuple[str, str]]:
    """
    Convert augmented samples to training pairs (input, target).

    Args:
        samples: List of augmented samples
        include_negatives: Whether to include negative examples in training

    Returns:
        List of (input_prompt, target_output) tuples
    """
    pairs = []

    for sample in samples:
        # Skip negative examples if not including them
        if sample.augmentation_type.startswith('negative') and not include_negatives:
            continue

        pairs.append((sample.prompt, sample.target))

    return pairs


def main():
    """Test the data augmenter."""
    from .data_loader import DataLoader

    print("Testing Data Augmenter")
    print("=" * 50)

    # Load some data
    loader = DataLoader('train.csv', 'test.csv')
    train_data, _ = loader.stratified_split()

    # Take first 5 puzzles for testing
    sample_puzzles = train_data[:5]

    augmenter = DataAugmenter(seed=42)

    # Test light augmentation
    print("\nLight Augmentation (first puzzle):")
    puzzle = sample_puzzles[0]
    light_samples = augmenter.light_augment(puzzle)
    for i, sample in enumerate(light_samples[:2]):
        print(f"  {i+1}. Type: {sample.augmentation_type}")
        print(f"     Prompt: {sample.prompt[:100]}...")
        print(f"     Target: {sample.target}")
        print()

    # Test format augmentation
    print(f"\nFormat Augmentation (first puzzle):")
    format_samples = augmenter.format_augment(puzzle)
    print(f"  Generated {len(format_samples)} format variations")
    for i, sample in enumerate(format_samples[:3]):
        print(f"  {i+1}. {sample.target}")

    # Test full dataset augmentation
    print(f"\nFull Dataset Augmentation (10 puzzles):")
    all_samples = augmenter.augment_dataset(
        sample_puzzles,
        max_format_variations=2,
        include_negative=False
    )

    # Create training pairs
    print(f"\nCreating training pairs...")
    pairs = create_training_pairs(all_samples)
    print(f"  Total training pairs: {len(pairs)}")
    print(f"  Sample pair 1:")
    print(f"    Input: {pairs[0][0][:150]}...")
    print(f"    Target: {pairs[0][1]}")

    print("\nDone!")


if __name__ == '__main__':
    main()
