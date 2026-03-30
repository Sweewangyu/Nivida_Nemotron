"""
Data loader for NVIDIA Nemotron Reasoning Challenge.

Handles loading and preprocessing of CSV training data with proper
stratification by answer type for robust validation splits.
"""

import csv
import re
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from sklearn.model_selection import train_test_split


class PuzzleData:
    """Container for puzzle data."""

    def __init__(self, id: str, prompt: str, answer: str):
        self.id = id
        self.prompt = prompt
        self.answer = answer.strip()

    def get_answer_type(self) -> str:
        """Classify answer type for stratification."""
        answer = self.answer

        # Binary (8-bit)
        if re.match(r'^[01]+$', answer):
            return 'binary'

        # Numeric (with or without decimals)
        if re.match(r'^[\d.]+$', answer):
            return 'numeric'

        # Text/other
        return 'text'


class DataLoader:
    """Load and split training data."""

    def __init__(self, train_csv_path: str, test_csv_path: str):
        self.train_csv_path = Path(train_csv_path)
        self.test_csv_path = Path(test_csv_path)
        self.train_data: List[PuzzleData] = []
        self.test_data: List[PuzzleData] = []

    def load_train(self) -> List[PuzzleData]:
        """Load training data from CSV."""
        if self.train_data:
            return self.train_data

        data = []
        with open(self.train_csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                puzzle = PuzzleData(
                    id=row['id'],
                    prompt=row['prompt'],
                    answer=row['answer']
                )
                data.append(puzzle)

        # Filter out any malformed data
        self.train_data = [d for d in data if d.prompt and d.answer]

        print(f"Loaded {len(self.train_data)} training samples")

        # Print answer type distribution
        type_counts = {}
        for d in self.train_data:
            atype = d.get_answer_type()
            type_counts[atype] = type_counts.get(atype, 0) + 1

        print(f"Answer type distribution:")
        for atype, count in sorted(type_counts.items()):
            print(f"  {atype}: {count} ({count/len(self.train_data)*100:.1f}%)")

        return self.train_data

    def load_test(self) -> List[PuzzleData]:
        """Load test data from CSV (for format checking)."""
        if self.test_data:
            return self.test_data

        data = []
        with open(self.test_csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Test data has no answer field
                puzzle = PuzzleData(
                    id=row['id'],
                    prompt=row['prompt'],
                    answer=''  # No answer for test data
                )
                data.append(puzzle)

        self.test_data = data
        print(f"Loaded {len(self.test_data)} test samples")
        return self.test_data

    def stratified_split(
        self,
        train_ratio: float = 0.9,
        random_seed: int = 42
    ) -> Tuple[List[PuzzleData], List[PuzzleData]]:
        """
        Split data into train/validation with stratification by answer type.

        Args:
            train_ratio: Fraction of data for training (0.9 = 90%)
            random_seed: Random seed for reproducibility

        Returns:
            Tuple of (train_data, val_data)
        """
        data = self.load_train()

        # Group by answer type
        type_groups = {}
        for puzzle in data:
            atype = puzzle.get_answer_type()
            if atype not in type_groups:
                type_groups[atype] = []
            type_groups[atype].append(puzzle)

        # Split each type separately
        train_data = []
        val_data = []

        for atype, puzzles in type_groups.items():
            type_train, type_val = train_test_split(
                puzzles,
                train_size=train_ratio,
                random_state=random_seed,
                stratify=[p.get_answer_type() for p in puzzles] if len(set([p.get_answer_type() for p in puzzles])) > 1 else None
            )
            train_data.extend(type_train)
            val_data.extend(type_val)

        # Shuffle the splits
        np.random.seed(random_seed)
        np.random.shuffle(train_data)
        np.random.shuffle(val_data)

        print(f"\nStratified split:")
        print(f"  Train: {len(train_data)} samples")
        print(f"  Validation: {len(val_data)} samples")

        # Check type distribution in splits
        print(f"\nValidation answer type distribution:")
        val_type_counts = {}
        for d in val_data:
            atype = d.get_answer_type()
            val_type_counts[atype] = val_type_counts.get(atype, 0) + 1
        for atype, count in sorted(val_type_counts.items()):
            print(f"  {atype}: {count}")

        return train_data, val_data

    def get_statistics(self) -> Dict:
        """Get statistics about the training data."""
        data = self.load_train()

        stats = {
            'total_samples': len(data),
            'answer_lengths': [len(d.answer) for d in data],
            'prompt_lengths': [len(d.prompt) for d in data],
            'answer_types': {}
        }

        for d in data:
            atype = d.get_answer_type()
            stats['answer_types'][atype] = stats['answer_types'].get(atype, 0) + 1

        stats['avg_answer_length'] = np.mean(stats['answer_lengths'])
        stats['avg_prompt_length'] = np.mean(stats['prompt_lengths'])

        return stats


def main():
    """Test the data loader."""
    loader = DataLoader('train.csv', 'test.csv')

    # Load and show statistics
    stats = loader.get_statistics()
    print(f"\nData Statistics:")
    print(f"  Total samples: {stats['total_samples']}")
    print(f"  Avg answer length: {stats['avg_answer_length']:.2f}")
    print(f"  Avg prompt length: {stats['avg_prompt_length']:.2f}")

    # Show sample data
    print(f"\nSample training data (first 2):")
    train_data = loader.load_train()
    for i, puzzle in enumerate(train_data[:2]):
        print(f"\nSample {i+1} (ID: {puzzle.id}):")
        print(f"  Answer type: {puzzle.get_answer_type()}")
        print(f"  Answer: {puzzle.answer}")
        print(f"  Prompt (truncated): {puzzle.prompt[:200]}...")

    # Split data
    train_split, val_split = loader.stratified_split()

    print(f"\nDone!")


if __name__ == '__main__':
    main()
