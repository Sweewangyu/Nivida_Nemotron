"""
Curriculum learning scheduler for progressive training.

Implements curriculum learning by ordering training examples
from easy to hard based on puzzle characteristics.
"""

import numpy as np
from typing import List, Tuple, Dict
from dataclasses import dataclass

from ..data.data_loader import PuzzleData
from ..data.prompt_parser import PromptParser, ParsedPrompt


@dataclass
class CurriculumStage:
    """Represents a stage in the curriculum."""
    name: str
    difficulty_min: float
    difficulty_max: float
    samples: List[PuzzleData]

    def __len__(self):
        return len(self.samples)


class DifficultyEstimator:
    """Estimate puzzle difficulty for curriculum learning."""

    def __init__(self):
        self.parser = PromptParser()

    def estimate(self, puzzle: PuzzleData) -> float:
        """
        Estimate difficulty of a puzzle on a scale of 0-1.

        Args:
            puzzle: Puzzle data

        Returns:
            Difficulty score (0 = easy, 1 = hard)
        """
        parsed = self.parser.parse(puzzle.prompt)

        # Base difficulty from prompt parser
        difficulty_map = {'easy': 0.2, 'medium': 0.5, 'hard': 0.8}
        base_difficulty = difficulty_map.get(
            self.parser.get_puzzle_difficulty(parsed),
            0.5
        )

        # Adjust based on answer type
        answer_type = puzzle.get_answer_type()
        if answer_type == 'binary':
            # Binary puzzles are generally easier
            type_adjustment = -0.1
        elif answer_type == 'numeric':
            # Numeric conversions are medium
            type_adjustment = 0.0
        else:
            # Text puzzles can be harder
            type_adjustment = 0.1

        # Adjust based on number of examples
        num_examples = parsed.get_example_count()
        if num_examples <= 3:
            example_adjustment = -0.1  # Fewer examples = harder
        elif num_examples >= 8:
            example_adjustment = 0.1  # Many examples = harder to generalize
        else:
            example_adjustment = 0.0

        # Adjust based on prompt length
        prompt_length = len(puzzle.prompt)
        if prompt_length < 200:
            length_adjustment = -0.1
        elif prompt_length > 500:
            length_adjustment = 0.1
        else:
            length_adjustment = 0.0

        # Combine and normalize to [0, 1]
        difficulty = base_difficulty + type_adjustment + example_adjustment + length_adjustment
        return max(0.0, min(1.0, difficulty))


class CurriculumScheduler:
    """Schedule training samples using curriculum learning."""

    def __init__(self, num_stages: int = 3):
        self.num_stages = num_stages
        self.estimator = DifficultyEstimator()

    def create_curriculum(
        self,
        puzzles: List[PuzzleData],
        random_seed: int = 42
    ) -> List[CurriculumStage]:
        """
        Create curriculum stages from puzzles.

        Args:
            puzzles: List of all training puzzles
            random_seed: Random seed for reproducibility

        Returns:
            List of curriculum stages
        """
        # Estimate difficulty for all puzzles
        difficulties = []
        for puzzle in puzzles:
            diff = self.estimator.estimate(puzzle)
            difficulties.append(diff)

        # Create stages
        stages = []
        stage_width = 1.0 / self.num_stages

        for i in range(self.num_stages):
            min_diff = i * stage_width
            max_diff = (i + 1) * stage_width

            # Find puzzles in this difficulty range
            stage_puzzles = [
                puzzles[j] for j, diff in enumerate(difficulties)
                if min_diff <= diff < max_diff
            ]

            # Shuffle within stage
            np.random.seed(random_seed + i)
            np.random.shuffle(stage_puzzles)

            stage_name = f"Stage_{i+1}"
            if i == 0:
                stage_name = "Easy"
            elif i == self.num_stages - 1:
                stage_name = "Hard"
            else:
                stage_name = f"Medium"

            stages.append(CurriculumStage(
                name=stage_name,
                difficulty_min=min_diff,
                difficulty_max=max_diff,
                samples=stage_puzzles
            ))

        return stages

    def get_stage_schedule(self, total_epochs: int) -> Dict[int, int]:
        """
        Get which stage to train on for each epoch.

        Args:
            total_epochs: Total training epochs

        Returns:
            Dict mapping epoch -> stage_index
        """
        schedule = {}

        # Spend more epochs on easier stages
        stage_allocation = [0.4, 0.4, 0.2]  # 40%, 40%, 20%
        stage_epochs = [int(total_epochs * frac) for frac in stage_allocation]

        # Distribute remaining epochs
        remaining = total_epochs - sum(stage_epochs)
        stage_epochs[0] += remaining  # Add to easy stage

        # Build schedule
        epoch = 0
        for stage_idx, num_epochs in enumerate(stage_epochs):
            for _ in range(num_epochs):
                schedule[epoch] = stage_idx
                epoch += 1

        return schedule

    def get_training_order(
        self,
        stage: CurriculumStage,
        epoch: int,
        total_epochs_in_stage: int
    ) -> List[PuzzleData]:
        """
        Get the order of training samples for a stage.

        Args:
            stage: Current curriculum stage
            epoch: Current epoch within the stage
            total_epochs_in_stage: Total epochs in this stage

        Returns:
            Ordered list of puzzles for this epoch
        """
        # For now, just shuffle
        # Could implement more sophisticated scheduling here
        # (e.g., progressively add harder samples within a stage)
        return stage.samples.copy()


def analyze_curriculum(stages: List[CurriculumStage]):
    """Print analysis of curriculum stages."""
    print("=" * 60)
    print("Curriculum Analysis")
    print("=" * 60)

    total_puzzles = sum(len(stage.samples) for stage in stages)

    for stage in stages:
        print(f"\n{stage.name} (Difficulty: {stage.difficulty_min:.2f} - {stage.difficulty_max:.2f})")
        print(f"  Samples: {len(stage.samples)} ({len(stage.samples)/total_puzzles*100:.1f}%)")

        # Analyze answer types in this stage
        type_counts = {}
        for puzzle in stage.samples[:min(100, len(stage.samples))]:  # Sample
            atype = puzzle.get_answer_type()
            type_counts[atype] = type_counts.get(atype, 0) + 1

        print(f"  Answer type distribution (sample):")
        for atype, count in sorted(type_counts.items()):
            print(f"    {atype}: {count}")

    print("=" * 60)


def main():
    """Test curriculum scheduler."""
    from ..data.data_loader import DataLoader

    print("Testing Curriculum Scheduler")
    print("=" * 50)

    # Load data
    loader = DataLoader('train.csv', 'test.csv')
    train_data, _ = loader.stratified_split()

    # Take subset for testing
    sample_data = train_data[:500]

    # Create curriculum
    scheduler = CurriculumScheduler(num_stages=3)
    stages = scheduler.create_curriculum(sample_data, random_seed=42)

    # Analyze
    analyze_curriculum(stages)

    # Test schedule
    total_epochs = 5
    schedule = scheduler.get_stage_schedule(total_epochs)
    print(f"\nTraining schedule for {total_epochs} epochs:")
    for epoch in range(total_epochs):
        stage_idx = schedule[epoch]
        print(f"  Epoch {epoch}: {stages[stage_idx].name} ({len(stages[stage_idx].samples)} samples)")

    print("\nDone!")


if __name__ == '__main__':
    main()
