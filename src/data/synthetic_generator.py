"""
Synthetic data generator for enhanced training.

Generates additional puzzle examples using a teacher model
to expand the training dataset while maintaining format compliance.
"""

import random
from typing import List, Dict, Optional
from dataclasses import dataclass

import torch

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError:
    raise ImportError(
        "Transformers library is required. "
        "Install with: pip install transformers"
    )

from .data_loader import PuzzleData


@dataclass
class SyntheticSample:
    """Synthetically generated training sample."""
    prompt: str
    answer: str
    puzzle_type: str
    quality_score: float


class SyntheticDataGenerator:
    """Generate synthetic training data using a teacher model."""

    def __init__(
        self,
        teacher_model: str = "meta-llama/Meta-Llama-3.1-70B-Instruct",
        device: str = "cuda"
    ):
        """
        Initialize generator.

        Args:
            teacher_model: Name/path of teacher model
            device: Device to run on
        """
        self.teacher_model = teacher_model
        self.device = device
        self.model = None
        self.tokenizer = None

    def load_teacher(self):
        """Load teacher model."""
        print(f"Loading teacher model: {self.teacher_model}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.teacher_model)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.teacher_model,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )
        self.model.eval()
        print("Teacher model loaded")

    def generate_binary_puzzles(
        self,
        num_samples: int = 100,
        bit_length: int = 8
    ) -> List[SyntheticSample]:
        """
        Generate binary bit manipulation puzzles.

        Args:
            num_samples: Number of puzzles to generate
            bit_length: Number of bits in the binary strings

        Returns:
            List of synthetic samples
        """
        samples = []

        # Define some common transformations
        transformations = [
            "reverse", "complement", "left_rotate_1", "right_rotate_1",
            "xor_10101010", "and_11110000", "or_00001111"
        ]

        for _ in range(num_samples):
            # Choose a transformation
            transform = random.choice(transformations)

            # Generate examples
            examples = []
            for _ in range(random.randint(3, 6)):
                input_bits = ''.join(random.choice('01') for _ in range(bit_length))

                # Apply transformation
                if transform == "reverse":
                    output_bits = input_bits[::-1]
                elif transform == "complement":
                    output_bits = ''.join('1' if b == '0' else '0' for b in input_bits)
                elif transform == "left_rotate_1":
                    output_bits = input_bits[1:] + input_bits[0]
                elif transform == "right_rotate_1":
                    output_bits = input_bits[-1] + input_bits[:-1]
                elif transform == "xor_10101010":
                    output_bits = ''.join('1' if (b != '1') else '0' for b, m in zip(input_bits, '10101010'[:bit_length]))
                elif transform == "and_11110000":
                    output_bits = ''.join('1' if b == '1' else '0' for b in input_bits[:4]) + ''.join('0' for _ in range(bit_length - 4))
                elif transform == "or_00001111":
                    output_bits = ''.join(input_bits[:4]) + ''.join('1' for _ in range(bit_length - 4))
                else:
                    output_bits = input_bits

                examples.append(f"{input_bits} -> {output_bits}")

            # Generate query
            query_input = ''.join(random.choice('01') for _ in range(bit_length))

            # Apply same transformation to query
            if transform == "reverse":
                query_output = query_input[::-1]
            elif transform == "complement":
                query_output = ''.join('1' if b == '0' else '0' for b in query_input)
            elif transform == "left_rotate_1":
                query_output = query_input[1:] + query_input[0]
            elif transform == "right_rotate_1":
                query_output = query_input[-1] + query_input[:-1]
            elif transform == "xor_10101010":
                query_output = ''.join('1' if (b != '1') else '0' for b, m in zip(query_input, '10101010'[:bit_length]))
            elif transform == "and_11110000":
                query_output = ''.join('1' if b == '1' else '0' for b in query_input[:4]) + ''.join('0' for _ in range(bit_length - 4))
            elif transform == "or_00001111":
                query_output = ''.join(query_input[:4]) + ''.join('1' for _ in range(bit_length - 4))
            else:
                query_output = query_input

            # Create prompt
            prompt = f"""In Alice's Wonderland, a secret bit manipulation rule transforms {bit_length}-bit binary numbers.

Here are some examples of input -> output:
{chr(10).join(examples)}

Now, determine the output for: {query_input}"""

            samples.append(SyntheticSample(
                prompt=prompt,
                answer=query_output,
                puzzle_type="binary",
                quality_score=1.0
            ))

        return samples

    def generate_numeric_conversion_puzzles(
        self,
        num_samples: int = 100
    ) -> List[SyntheticSample]:
        """
        Generate numeric conversion puzzles.

        Args:
            num_samples: Number of puzzles to generate

        Returns:
            List of synthetic samples
        """
        samples = []

        # Define conversion factors
        conversions = [
            ("meters to feet", 3.28084),
            ("feet to meters", 0.3048),
            ("kilometers to miles", 0.621371),
            ("miles to kilometers", 1.60934),
            ("kilograms to pounds", 2.20462),
            ("pounds to kilograms", 0.453592),
        ]

        for _ in range(num_samples):
            conversion_name, factor = random.choice(conversions)

            # Generate examples
            examples = []
            for _ in range(random.randint(3, 5)):
                input_val = round(random.uniform(1, 100), 2)
                output_val = round(input_val * factor, 2)
                examples.append(f"{input_val} {conversion_name.split(' to ')[0]} becomes {output_val}")

            # Generate query
            query_input = round(random.uniform(1, 100), 2)
            query_output = round(query_input * factor, 2)

            # Create prompt
            prompt = f"""In Alice's Wonderland, a secret unit conversion is applied to measurements.
For example:
{chr(10).join(examples)}

Now, convert the following measurement: {query_input} {conversion_name.split(' to ')[0]}"""

            samples.append(SyntheticSample(
                prompt=prompt,
                answer=str(query_output),
                puzzle_type="numeric_conversion",
                quality_score=1.0
            ))

        return samples

    def generate_all_puzzles(
        self,
        num_binary: int = 500,
        num_numeric: int = 500,
        num_text: int = 500
    ) -> List[SyntheticSample]:
        """
        Generate all types of puzzles.

        Args:
            num_binary: Number of binary puzzles
            num_numeric: Number of numeric puzzles
            num_text: Number of text puzzles

        Returns:
            List of all synthetic samples
        """
        print("Generating synthetic training data...")

        all_samples = []

        print(f"  Generating {num_binary} binary puzzles...")
        all_samples.extend(self.generate_binary_puzzles(num_binary))

        print(f"  Generating {num_numeric} numeric puzzles...")
        all_samples.extend(self.generate_numeric_conversion_puzzles(num_numeric))

        # Note: Text puzzles would require a more sophisticated generator
        # This is a placeholder for future enhancement
        print(f"  Note: Text puzzle generation requires teacher model (placeholder)")

        print(f"Total synthetic samples generated: {len(all_samples)}")

        return all_samples

    def filter_synthetic_data(
        self,
        samples: List[SyntheticSample],
        min_quality: float = 0.5
    ) -> List[SyntheticSample]:
        """
        Filter synthetic data by quality.

        Args:
            samples: List of synthetic samples
            min_quality: Minimum quality score

        Returns:
            Filtered list of samples
        """
        filtered = [s for s in samples if s.quality_score >= min_quality]
        print(f"Filtered {len(samples)} samples down to {len(filtered)} (quality ≥ {min_quality})")
        return filtered


def convert_synthetic_to_puzzles(samples: List[SyntheticSample]) -> List[PuzzleData]:
    """Convert synthetic samples to PuzzleData format."""
    puzzles = []
    for i, sample in enumerate(samples):
        puzzle = PuzzleData(
            id=f"synthetic_{i:06d}",
            prompt=sample.prompt,
            answer=sample.answer
        )
        puzzles.append(puzzle)
    return puzzles


def main():
    """Test synthetic data generator."""
    print("Testing Synthetic Data Generator")
    print("=" * 50)

    # Note: This is a test configuration
    # For actual generation, you'd need to load a teacher model

    print("\nThis module can generate synthetic puzzles for:")
    print("  1. Binary bit manipulation puzzles")
    print("  2. Numeric conversion puzzles")
    print("  3. Text encryption puzzles (requires teacher model)")

    print("\nExample usage:")
    print("""
    from src.data.synthetic_generator import SyntheticDataGenerator

    generator = SyntheticDataGenerator()
    generator.load_teacher()

    # Generate puzzles
    samples = generator.generate_all_puzzles(
        num_binary=500,
        num_numeric=500,
        num_text=500
    )

    # Convert to training format
    puzzles = convert_synthetic_to_puzzles(samples)
    """)

    # Test without teacher model (generates simple puzzles)
    generator = SyntheticDataGenerator()

    # Test binary puzzle generation
    print("\nTesting binary puzzle generation (without teacher)...")
    binary_samples = generator.generate_binary_puzzles(num_samples=2)
    for sample in binary_samples:
        print(f"\nSample (type: {sample.puzzle_type}):")
        print(f"  Answer: {sample.answer}")
        print(f"  Prompt: {sample.prompt[:200]}...")

    # Test numeric conversion puzzles
    print("\nTesting numeric conversion puzzle generation...")
    numeric_samples = generator.generate_numeric_conversion_puzzles(num_samples=2)
    for sample in numeric_samples:
        print(f"\nSample (type: {sample.puzzle_type}):")
        print(f"  Answer: {sample.answer}")
        print(f"  Prompt: {sample.prompt[:200]}...")

    print("\nDone!")


if __name__ == '__main__':
    main()
