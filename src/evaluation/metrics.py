"""
Evaluation metrics for NVIDIA Nemotron Reasoning Challenge.

Implements answer extraction and metrics calculation that match
the official competition evaluation logic.
"""

import re
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
from collections import Counter


@dataclass
class EvaluationResult:
    """Result of model evaluation."""
    total_samples: int
    boxed_compliant: int
    correctly_extracted: int
    correct_answers: int
    accuracy: float
    boxed_compliance_rate: float
    extraction_success_rate: float
    average_output_length: float
    errors: List[str]


class AnswerExtractor:
    """
    Extract final answers from model outputs.

    Matches the official competition's extract_final_answer logic.
    """

    def __init__(self):
        # Priority 1: \\boxed{...} format (official priority)
        self.boxed_pattern = re.compile(r'\\boxed\{([^}]*)\}')

        # Fallback patterns (not used in official scoring, but useful for debugging)
        self.answer_patterns = [
            r'(?:The answer is|The result is|The solution is|The output is|Therefore)[\s:]*([^\n.]+)',
            r'Answer:\s*([^\n.]+)',
            r'Final answer:\s*([^\n.]+)',
        ]

    def extract(self, output: str) -> Optional[str]:
        """
        Extract final answer from model output.

        Priority:
        1. \\boxed{...} format (official)
        2. Fallback patterns (not scored, but for debugging)

        Args:
            output: Model output text

        Returns:
            Extracted answer or None if not found in boxed format
        """
        # Priority 1: \\boxed{} format
        boxed_match = self.boxed_pattern.search(output)
        if boxed_match:
            return boxed_match.group(1).strip()

        # Priority 2: Fallback patterns (for debugging only)
        # These will get 0 score in official evaluation!
        for pattern in self.answer_patterns:
            match = re.search(pattern, output, re.IGNORECASE)
            if match:
                # Return None to indicate this won't score
                return None

        return None

    def extract_with_fallback(self, output: str) -> Optional[str]:
        """
        Extract answer with fallback patterns for internal evaluation.

        Args:
            output: Model output text

        Returns:
            Extracted answer (from boxed or fallback)
        """
        # Try boxed format first
        boxed_match = self.boxed_pattern.search(output)
        if boxed_match:
            return boxed_match.group(1).strip()

        # Try fallback patterns
        for pattern in self.answer_patterns:
            match = re.search(pattern, output, re.IGNORECASE)
            if match:
                return match.group(1).strip()

        return None


class MetricsCalculator:
    """Calculate evaluation metrics."""

    def __init__(self):
        self.extractor = AnswerExtractor()

    def calculate(
        self,
        outputs: List[str],
        ground_truths: List[str],
        use_fallback: bool = False
    ) -> EvaluationResult:
        """
        Calculate evaluation metrics.

        Args:
            outputs: List of model outputs
            ground_truths: List of ground truth answers
            use_fallback: Whether to use fallback extraction for internal eval

        Returns:
            EvaluationResult with all metrics
        """
        assert len(outputs) == len(ground_truths), "Outputs and ground truths must match"

        total = len(outputs)
        boxed_compliant = 0
        correctly_extracted = 0
        correct_answers = 0
        total_output_length = 0
        errors = []

        for output, truth in zip(outputs, ground_truths):
            output_length = len(output)
            total_output_length += output_length

            # Extract answer
            if use_fallback:
                extracted = self.extractor.extract_with_fallback(output)
            else:
                extracted = self.extractor.extract(output)

            # Check if output has boxed format
            if self.extractor.boxed_pattern.search(output):
                boxed_compliant += 1

            # Check if extraction succeeded
            if extracted is not None:
                correctly_extracted += 1

                # Check correctness
                if extracted.strip() == truth.strip():
                    correct_answers += 1
                else:
                    errors.append(f"Wrong answer: got '{extracted}', expected '{truth}'")
            else:
                errors.append(f"No extractable answer in output")

        # Calculate rates
        accuracy = correct_answers / total if total > 0 else 0.0
        boxed_compliance_rate = boxed_compliant / total if total > 0 else 0.0
        extraction_success_rate = correctly_extracted / total if total > 0 else 0.0
        avg_output_length = total_output_length / total if total > 0 else 0.0

        return EvaluationResult(
            total_samples=total,
            boxed_compliant=boxed_compliant,
            correctly_extracted=correctly_extracted,
            correct_answers=correct_answers,
            accuracy=accuracy,
            boxed_compliance_rate=boxed_compliance_rate,
            extraction_success_rate=extraction_success_rate,
            average_output_length=avg_output_length,
            errors=errors[:10]  # Limit to first 10 errors
        )

    def print_results(self, result: EvaluationResult, verbose: bool = False):
        """Print evaluation results."""
        print("=" * 60)
        print("Evaluation Results")
        print("=" * 60)
        print(f"Total samples: {result.total_samples}")
        print(f"Correct answers: {result.correct_answers}")
        print(f"Accuracy: {result.accuracy:.4f} ({result.accuracy*100:.2f}%)")
        print(f"\nFormat Metrics:")
        print(f"  Boxed compliance: {result.boxed_compliant}/{result.total_samples} "
              f"({result.boxed_compliance_rate*100:.2f}%)")
        print(f"  Extraction success: {result.correctly_extracted}/{result.total_samples} "
              f"({result.extraction_success_rate*100:.2f}%)")
        print(f"\nOutput Statistics:")
        print(f"  Average output length: {result.average_output_length:.2f} characters")

        if verbose and result.errors:
            print(f"\nSample Errors (first {len(result.errors)}):")
            for error in result.errors[:5]:
                print(f"  - {error}")

        print("=" * 60)


def validate_format_compliance(outputs: List[str]) -> Tuple[int, int]:
    """
    Validate that all outputs use \\boxed{} format.

    Args:
        outputs: List of model outputs

    Returns:
        Tuple of (compliant_count, total_count)
    """
    extractor = AnswerExtractor()
    compliant = 0
    for output in outputs:
        if extractor.boxed_pattern.search(output):
            compliant += 1
    return compliant, len(outputs)


def analyze_error_types(
    outputs: List[str],
    ground_truths: List[str],
    max_errors: int = 20
) -> Dict[str, int]:
    """
    Analyze types of errors.

    Args:
        outputs: List of model outputs
        ground_truths: List of ground truth answers
        max_errors: Maximum errors to analyze

    Returns:
        Dict mapping error type to count
    """
    extractor = AnswerExtractor()
    error_types = Counter()

    for output, truth in zip(outputs[:max_errors], ground_truths[:max_errors]):
        extracted = extractor.extract(output)

        if extracted is None:
            error_types['no_boxed_format'] += 1
        elif extracted.strip() != truth.strip():
            # Determine error type
            if extracted.strip().lower() == truth.strip().lower():
                error_types['case_mismatch'] += 1
            elif extracted.strip().replace(' ', '') == truth.strip().replace(' ', ''):
                error_types['whitespace_mismatch'] += 1
            else:
                error_types['wrong_answer'] += 1

    return dict(error_types)


def main():
    """Test metrics calculator."""
    print("Testing Metrics Calculator")
    print("=" * 50)

    calculator = MetricsCalculator()

    # Sample outputs and ground truths
    outputs = [
        "The pattern is... \\boxed{10010111}",
        "\\boxed{cat imagines book}",
        "The answer is 42",  # No boxed format
        "\\boxed{XXXVIII}",
        "Pattern identified. \\boxed{16.65}",
        "Some reasoning here... \\boxed{wrong}",
    ]
    ground_truths = [
        "10010111",
        "cat imagines book",
        "42",
        "XXXVIII",
        "16.65",
        "16.65",  # Wrong answer
    ]

    # Calculate metrics
    result = calculator.calculate(outputs, ground_truths)
    calculator.print_results(result, verbose=True)

    # Analyze error types
    print("\nError Type Analysis:")
    error_types = analyze_error_types(outputs, ground_truths)
    for error_type, count in error_types.items():
        print(f"  {error_type}: {count}")

    # Test with fallback
    print("\nWith Fallback Extraction:")
    result_fallback = calculator.calculate(outputs, ground_truths, use_fallback=True)
    print(f"  Accuracy: {result_fallback.accuracy:.4f}")

    print("\nDone!")


if __name__ == '__main__':
    main()
