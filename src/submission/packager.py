"""
Submission packager for NVIDIA Nemotron Reasoning Challenge.

Creates submission.zip containing the LoRA adapter in the format
required by the competition.
"""

import os
import zipfile
from pathlib import Path
from typing import Optional, List
import json
from datetime import datetime


class SubmissionPackager:
    """Package LoRA adapter into submission.zip."""

    def __init__(
        self,
        adapter_path: str,
        output_path: Optional[str] = None
    ):
        """
        Initialize packager.

        Args:
            adapter_path: Path to directory containing adapter files
            output_path: Optional custom output path for submission.zip
        """
        self.adapter_path = Path(adapter_path)
        self.output_path = Path(output_path) if output_path else Path("submission.zip")

    def validate_adapter(self) -> tuple[bool, List[str]]:
        """
        Validate that adapter directory contains required files.

        Returns:
            Tuple of (is_valid, list of issues)
        """
        issues = []

        # Check required files
        required_files = [
            "adapter_model.safetensors",
            "adapter_config.json"
        ]

        for filename in required_files:
            filepath = self.adapter_path / filename
            if not filepath.exists():
                issues.append(f"Required file not found: {filename}")

        # Check LoRA rank in config
        config_path = self.adapter_path / "adapter_config.json"
        if config_path.exists():
            try:
                with open(config_path, 'r') as f:
                    config = json.load(f)

                r = config.get('r', 0)
                if r > 32:
                    issues.append(f"LoRA rank {r} exceeds maximum allowed value of 32")
            except Exception as e:
                issues.append(f"Failed to parse adapter_config.json: {e}")

        is_valid = len(issues) == 0
        return is_valid, issues

    def create_submission(
        self,
        include_readme: bool = True,
        readme_content: Optional[str] = None
    ) -> str:
        """
        Create submission.zip from adapter.

        Args:
            include_readme: Whether to include README.md in the zip
            readme_content: Optional custom README content

        Returns:
            Path to created submission.zip
        """
        # Validate adapter first
        is_valid, issues = self.validate_adapter()
        if not is_valid:
            raise ValueError(
                f"Adapter validation failed:\n" + "\n".join(f"  - {issue}" for issue in issues)
            )

        print(f"Creating submission.zip from: {self.adapter_path}")

        # Create README if requested
        readme_path = None
        if include_readme:
            if readme_content is None:
                readme_content = self._generate_readme()

            readme_path = self.adapter_path / "README.md"
            with open(readme_path, 'w') as f:
                f.write(readme_content)
            print(f"Created README.md")

        # Create zip file
        files_to_include = [
            "adapter_model.safetensors",
            "adapter_config.json",
        ]

        if include_readme:
            files_to_include.append("README.md")

        with zipfile.ZipFile(self.output_path, 'w', zipfile.ZIP_DEFLATED) as zf:
            for filename in files_to_include:
                filepath = self.adapter_path / filename
                if filepath.exists():
                    zf.write(filepath, filename)
                    print(f"  Added: {filename}")
                else:
                    print(f"  Warning: {filename} not found, skipping")

        print(f"\n✓ Submission created: {self.output_path}")

        # Print file info
        file_size = self.output_path.stat().st_size / (1024 * 1024)  # MB
        print(f"  File size: {file_size:.2f} MB")

        # List contents
        print("\nSubmission contents:")
        with zipfile.ZipFile(self.output_path, 'r') as zf:
            for info in zf.infolist():
                print(f"  - {info.filename} ({info.file_size:,} bytes)")

        return str(self.output_path)

    def _generate_readme(self) -> str:
        """Generate README content for submission."""
        readme = f"""# NVIDIA Nemotron Reasoning Challenge Submission

## Model Information

- **Base Model**: NVIDIA Nemotron-3-Nano-30B
- **Training Method**: LoRA (Low-Rank Adaptation) fine-tuning
- **Submission Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S UTC')}

## LoRA Configuration

This submission contains a LoRA adapter with:
- **Rank**: ≤ 32 (as required by competition rules)
- **Target Modules**: Attention and MLP layers

## Training Details

The model was trained using Supervised Fine-Tuning (SFT) with:
- Format-focused training to ensure \\boxed{{}} compliance
- Data augmentation for robust format handling
- Curriculum learning for progressive difficulty

## Evaluation Approach

The model outputs answers in the required format:
```
\\boxed{{answer}}
```

This format is prioritized by the competition's answer extraction logic.

## Files

- `adapter_model.safetensors`: LoRA adapter weights
- `adapter_config.json`: LoRA configuration

## Notes

- This LoRA adapter should be loaded onto the base Nemotron-3-Nano-30B model
- Generation uses temperature=0 for deterministic output
- Maximum output tokens: 512 (within competition limits)
"""

        return readme

    def verify_submission(self, submission_path: Optional[str] = None) -> bool:
        """
        Verify that submission.zip is valid.

        Args:
            submission_path: Optional path to submission.zip (uses self.output_path if None)

        Returns:
            True if valid, raises exception otherwise
        """
        submission_path = Path(submission_path) if submission_path else self.output_path

        if not submission_path.exists():
            raise FileNotFoundError(f"Submission not found: {submission_path}")

        print(f"\nVerifying submission: {submission_path}")

        # Check that it's a valid zip file
        try:
            with zipfile.ZipFile(submission_path, 'r') as zf:
                files = zf.namelist()
                print(f"✓ Valid ZIP file")
                print(f"  Contains {len(files)} files:")
                for filename in files:
                    info = zf.getinfo(filename)
                    print(f"    - {filename} ({info.file_size:,} bytes)")

                # Check required files
                required_files = ["adapter_model.safetensors", "adapter_config.json"]
                for req_file in required_files:
                    if req_file not in files:
                        raise ValueError(f"Required file missing: {req_file}")

                print(f"\n✓ All required files present")

        except zipfile.BadZipFile:
            raise ValueError("Invalid ZIP file")

        return True


def main():
    """Test submission packager."""
    print("Testing Submission Packager")
    print("=" * 50)

    # Note: This is a test configuration
    # For actual packaging, provide a real adapter path

    print("\nThis module requires:")
    print("  1. A trained LoRA adapter directory")
    print("  2. Required files: adapter_model.safetensors, adapter_config.json")
    print("\nExample usage:")
    print("""
    from src.submission.packager import SubmissionPackager

    packager = SubmissionPackager(
        adapter_path='./outputs/final',
        output_path='submission.zip'
    )

    # Create submission
    packager.create_submission()

    # Verify submission
    packager.verify_submission()
    """)

    print("\nCompetition Requirements:")
    print("  ✓ LoRA rank ≤ 32")
    print("  ✓ Files: adapter_model.safetensors, adapter_config.json")
    print("  ✓ Optional: README.md")

    print("\nDone!")


if __name__ == '__main__':
    main()
