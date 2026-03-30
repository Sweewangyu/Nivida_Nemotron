"""
LoRA configuration for NVIDIA Nemotron 3 Nano training.

Provides optimized LoRA settings for the Nemotron 3 Nano model
with the constraint of rank ≤ 32.
"""

from dataclasses import dataclass
from typing import List, Optional

try:
    from peft import LoraConfig, TaskType
except ImportError:
    raise ImportError(
        "PEFT library is required. Install with: pip install peft"
    )


@dataclass
class LoRASettings:
    """Configuration for LoRA fine-tuning."""

    # LoRA parameters
    rank: int = 32  # Maximum allowed by competition
    alpha: int = 64  # 2x rank is a proven starting point
    dropout: float = 0.05  # Prevents overfitting

    # Target modules
    target_modules: Optional[List[str]] = None

    # Task type
    task_type: str = "CAUSAL_LM"

    # Bias configuration
    bias: str = "none"  # Options: "none", "all", "lora_only"

    # Inference mode
    inference_mode: bool = False

    def get_config(self) -> LoraConfig:
        """Convert to PEFT LoraConfig."""
        if self.target_modules is None:
            # Default target modules for Nemotron/LLaMA-style models
            self.target_modules = [
                # Attention layers
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                # MLP layers
                "gate_proj",
                "up_proj",
                "down_proj",
            ]

        return LoraConfig(
            r=self.rank,
            lora_alpha=self.alpha,
            target_modules=self.target_modules,
            lora_dropout=self.dropout,
            bias=self.bias,
            task_type=TaskType.CAUSAL_LM,
            inference_mode=self.inference_mode,
        )


class LoRAConfigPresets:
    """Pre-configured LoRA settings for different scenarios."""

    @staticmethod
    def get_full_model() -> LoRASettings:
        """
        Full model LoRA configuration.

        Injects LoRA into all attention and MLP layers for maximum flexibility.
        Best for: Full training with enough compute.
        """
        return LoRASettings(
            rank=32,
            alpha=64,
            dropout=0.05,
            target_modules=[
                # Attention layers
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                # MLP layers
                "gate_proj",
                "up_proj",
                "down_proj",
            ]
        )

    @staticmethod
    def get_attention_only() -> LoRASettings:
        """
        Attention-only LoRA configuration.

        Injects LoRA only into attention layers.
        Best for: Faster training, memory-constrained setups.
        """
        return LoRASettings(
            rank=32,
            alpha=64,
            dropout=0.05,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
            ]
        )

    @staticmethod
    def get_conservative() -> LoRASettings:
        """
        Conservative LoRA configuration.

        Lower rank and alpha for minimal changes.
        Best for: Initial experiments, stability testing.
        """
        return LoRASettings(
            rank=16,
            alpha=32,
            dropout=0.1,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
            ]
        )

    @staticmethod
    def get_aggressive() -> LoRASettings:
        """
        Aggressive LoRA configuration.

        Maximum rank and alpha for maximum adaptability.
        Best for: Final training, maximizing performance.
        """
        return LoRASettings(
            rank=32,
            alpha=96,  # 3x rank for more expressivity
            dropout=0.03,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ]
        )


def validate_lora_config(config: LoraConfig) -> bool:
    """
    Validate that LoRA config meets competition requirements.

    Args:
        config: LoraConfig to validate

    Returns:
        True if valid, raises ValueError if not
    """
    # Check rank constraint
    if config.r > 32:
        raise ValueError(
            f"LoRA rank {config.r} exceeds maximum allowed value of 32. "
            "Please reduce rank to ≤ 32 for competition compliance."
        )

    # Check task type
    if config.task_type != TaskType.CAUSAL_LM:
        raise ValueError(
            f"Task type must be CAUSAL_LM, got {config.task_type}"
        )

    # Check dropout
    if not (0 <= config.lora_dropout <= 1):
        raise ValueError(
            f"LoRA dropout must be between 0 and 1, got {config.lora_dropout}"
        )

    return True


def print_lora_config(config: LoraConfig):
    """Print LoRA configuration details."""
    print("=" * 60)
    print("LoRA Configuration")
    print("=" * 60)
    print(f"  Rank (r): {config.r}")
    print(f"  Alpha: {config.lora_alpha}")
    print(f"  Alpha/Rank ratio: {config.lora_alpha / config.r:.2f}")
    print(f"  Dropout: {config.lora_dropout}")
    print(f"  Task type: {config.task_type}")
    print(f"  Bias: {config.bias}")
    print(f"  Target modules: {', '.join(config.target_modules)}")
    print(f"  Inference mode: {config.inference_mode}")

    # Count trainable parameters estimate
    # This is approximate - actual count depends on model architecture
    n_targets = len(config.target_modules)
    estimated_params = n_targets * config.r * (2 * 4096)  # Assuming 4096 hidden size
    print(f"  Estimated trainable params: ~{estimated_params:,}")
    print("=" * 60)


def main():
    """Test LoRA configuration."""
    print("Testing LoRA Configuration")
    print("=" * 50)

    # Test different presets
    presets = [
        ("Full Model", LoRAConfigPresets.get_full_model()),
        ("Attention Only", LoRAConfigPresets.get_attention_only()),
        ("Conservative", LoRAConfigPresets.get_conservative()),
        ("Aggressive", LoRAConfigPresets.get_aggressive()),
    ]

    for name, settings in presets:
        print(f"\n{name} Preset:")
        config = settings.get_config()
        print_lora_config(config)

        # Validate
        try:
            validate_lora_config(config)
            print("✓ Validation passed")
        except ValueError as e:
            print(f"✗ Validation failed: {e}")

    print("\nDone!")


if __name__ == '__main__':
    main()
