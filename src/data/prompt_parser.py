"""
Prompt parser for extracting structure from puzzle prompts.

Parses the examples section and query section from prompts
to enable better understanding and processing of puzzle patterns.
"""

import re
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class ExamplePair:
    """Represents an input-output example pair."""
    input_text: str
    output_text: str

    def __str__(self) -> str:
        return f"{self.input_text} -> {self.output_text}"


@dataclass
class ParsedPrompt:
    """Structured representation of a puzzle prompt."""
    introduction: str
    examples: List[ExamplePair]
    query: str

    def get_example_count(self) -> int:
        """Return number of examples in the prompt."""
        return len(self.examples)

    def has_examples(self) -> bool:
        """Check if prompt has example pairs."""
        return len(self.examples) > 0


class PromptParser:
    """Parser for puzzle prompts."""

    def __init__(self):
        # Pattern for input->output examples
        self.example_pattern = re.compile(
            r'^([^\n]+?)\s*->\s*([^\n]+)$',
            re.MULTILINE
        )

        # Pattern for "Now,..." query sections
        self.query_patterns = [
            r'Now,\s*(?:determine|solve|calculate|convert|decrypt|write|find)\s*.*',
            r'Query:\s*.*',
        ]

    def parse(self, prompt: str) -> ParsedPrompt:
        """
        Parse a puzzle prompt into structured components.

        Args:
            prompt: The raw prompt text

        Returns:
            ParsedPrompt with introduction, examples, and query
        """
        lines = prompt.strip().split('\n')

        introduction = []
        examples = []
        query = []
        in_query_section = False

        for line in lines:
            line = line.strip()

            # Check if we're entering the query section
            if self._is_query_line(line):
                in_query_section = True
                query.append(line)
                continue

            # Check if line is an example pair
            if not in_query_section and self._is_example_line(line):
                input_text, output_text = self._parse_example_line(line)
                if input_text and output_text:
                    examples.append(ExamplePair(input_text, output_text))
                continue

            # Otherwise, add to appropriate section
            if in_query_section:
                query.append(line)
            else:
                introduction.append(line)

        return ParsedPrompt(
            introduction='\n'.join(introduction).strip(),
            examples=examples,
            query='\n'.join(query).strip()
        )

    def _is_query_line(self, line: str) -> bool:
        """Check if a line is the start of the query section."""
        for pattern in self.query_patterns:
            if re.match(pattern, line, re.IGNORECASE):
                return True
        return False

    def _is_example_line(self, line: str) -> bool:
        """Check if a line contains an input->output example."""
        return bool(self.example_pattern.match(line))

    def _parse_example_line(self, line: str) -> Tuple[Optional[str], Optional[str]]:
        """
        Parse an input->output example line.

        Returns:
            Tuple of (input_text, output_text)
        """
        match = self.example_pattern.match(line)
        if match:
            return match.group(1).strip(), match.group(2).strip()
        return None, None

    def extract_patterns(self, examples: List[ExamplePair]) -> Dict:
        """
        Analyze examples to infer pattern characteristics.

        Args:
            examples: List of example pairs

        Returns:
            Dict with pattern analysis
        """
        if not examples:
            return {
                'has_examples': False,
                'pattern_type': 'unknown'
            }

        # Analyze the first few examples to infer pattern type
        sample_input = examples[0].input_text
        sample_output = examples[0].output_text

        patterns = {
            'has_examples': True,
            'num_examples': len(examples),
        }

        # Binary patterns
        if re.match(r'^[01]+$', sample_input) and re.match(r'^[01]+$', sample_output):
            patterns['pattern_type'] = 'binary_manipulation'
            patterns['input_type'] = 'binary'
            patterns['output_type'] = 'binary'
            patterns['input_length'] = len(sample_input)
            patterns['output_length'] = len(sample_output)

        # Text encryption
        elif sample_input.isalpha() and sample_output.isalpha():
            patterns['pattern_type'] = 'text_encryption'
            patterns['input_type'] = 'text'
            patterns['output_type'] = 'text'
            patterns['input_word_count'] = len(sample_input.split())
            patterns['output_word_count'] = len(sample_output.split())

        # Numeric patterns
        elif re.match(r'^[\d.]+$', sample_input) and re.match(r'^[\d.]+$', sample_output):
            patterns['pattern_type'] = 'numeric_conversion'
            patterns['input_type'] = 'numeric'
            patterns['output_type'] = 'numeric'

        # Mixed or other
        else:
            patterns['pattern_type'] = 'mixed_or_complex'
            patterns['input_type'] = 'complex'
            patterns['output_type'] = 'complex'

        return patterns

    def get_puzzle_difficulty(self, parsed: ParsedPrompt) -> str:
        """
        Estimate puzzle difficulty based on prompt characteristics.

        Args:
            parsed: ParsedPrompt object

        Returns:
            Difficulty level: 'easy', 'medium', or 'hard'
        """
        # Binary puzzles are generally easier
        if len(parsed.examples) > 0:
            first_input = parsed.examples[0].input_text
            if re.match(r'^[01]+$', first_input):
                return 'easy'

        # Simple conversions are medium
        if len(parsed.examples) >= 3 and len(parsed.examples) <= 5:
            return 'medium'

        # Complex puzzles with many examples
        if len(parsed.examples) > 8:
            return 'hard'

        # Longer prompts tend to be harder
        prompt_tokens = len(parsed.introduction.split()) + len(parsed.query.split())
        if prompt_tokens > 100:
            return 'hard'

        return 'medium'


def main():
    """Test the prompt parser."""
    parser = PromptParser()

    # Test with a sample prompt
    sample_prompt = """In Alice's Wonderland, a secret bit manipulation rule transforms 8-bit binary numbers. The transformation involves operations like bit shifts, rotations, XOR, AND, OR, NOT, and possibly majority or choice functions.

Here are some examples of input -> output:
01010001 -> 11011101
00001001 -> 01101101
00010101 -> 01010101

Now, determine the output for: 00110100"""

    print("Testing Prompt Parser")
    print("=" * 50)

    parsed = parser.parse(sample_prompt)

    print(f"\nParsed Prompt Structure:")
    print(f"  Introduction (truncated): {parsed.introduction[:100]}...")
    print(f"  Number of examples: {parsed.get_example_count()}")
    print(f"  Query: {parsed.query}")

    print(f"\nExamples:")
    for i, example in enumerate(parsed.examples[:3]):
        print(f"  {i+1}. {example}")

    patterns = parser.extract_patterns(parsed.examples)
    print(f"\nPattern Analysis:")
    for key, value in patterns.items():
        print(f"  {key}: {value}")

    difficulty = parser.get_puzzle_difficulty(parsed)
    print(f"\nEstimated Difficulty: {difficulty}")

    print("\nDone!")


if __name__ == '__main__':
    main()
