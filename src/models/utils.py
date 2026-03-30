"""
Model utilities for NVIDIA Nemotron 3 Nano.

Provides helper functions for loading, saving, and working with
the Nemotron model and LoRA adapters.
"""

import torch
from pathlib import Path
from typing import Optional, Dict, Any

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel, get_peft_model, PeftConfig
except ImportError:
    raise ImportError(
        "Transformers and PEFT libraries are required. "
        "Install with: pip install transformers peft"
    )


def load_base_model(
    model_name: str = "nvidia/Nemotron-3-Nano-30B",
    device: str = "cuda",
    torch_dtype: torch.dtype = torch.bfloat16,
    trust_remote_code: bool = True
) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Load base Nemotron model and tokenizer.

    Args:
        model_name: Name/path of the model
        device: Device to load model on
        torch_dtype: Data type for model weights
        trust_remote_code: Whether to trust remote code

    Returns:
        Tuple of (model, tokenizer)
    """
    print(f"Loading base model: {model_name}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code
    )

    # Set pad token if not set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map=device if device != "auto" else "auto",
        trust_remote_code=trust_remote_code
    )

    print("Base model loaded successfully")
    print(f"  Model dtype: {torch_dtype}")
    print(f"  Pad token: {tokenizer.pad_token}")

    return model, tokenizer


def load_model_with_adapter(
    adapter_path: str,
    base_model_name: str = "nvidia/Nemotron-3-Nano-30B",
    device: str = "cuda",
    torch_dtype: torch.dtype = torch.bfloat16
) -> tuple[PeftModel, AutoTokenizer]:
    """
    Load base model with LoRA adapter.

    Args:
        adapter_path: Path to LoRA adapter directory
        base_model_name: Name/path of base model
        device: Device to load model on
        torch_dtype: Data type for model weights

    Returns:
        Tuple of (model_with_adapter, tokenizer)
    """
    print(f"Loading model with adapter from: {adapter_path}")

    # Load base model
    base_model, tokenizer = load_base_model(
        base_model_name,
        device=device,
        torch_dtype=torch_dtype
    )

    # Load adapter
    model = PeftModel.from_pretrained(
        base_model,
        adapter_path,
        torch_dtype=torch_dtype
    )
    model.eval()

    print("Model with adapter loaded successfully")

    return model, tokenizer


def merge_adapter(
    model: PeftModel,
    save_path: str,
    safe_merge: bool = True
) -> None:
    """
    Merge LoRA adapter into base model.

    Args:
        model: PEFT model with adapter
        save_path: Path to save merged model
        safe_merge: Whether to use safe merge
    """
    print("Merging adapter into base model...")

    merged_model = model.merge_and_unload(safe_merge=safe_merge)

    # Save merged model
    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)

    merged_model.save_pretrained(str(save_path))
    model.tokenizer.save_pretrained(str(save_path))

    print(f"Merged model saved to: {save_path}")


def save_adapter_only(
    model: PeftModel,
    save_path: str
) -> None:
    """
    Save only the LoRA adapter.

    Args:
        model: PEFT model
        save_path: Path to save adapter
    """
    print(f"Saving adapter to: {save_path}")

    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(str(save_path))

    print("Adapter saved successfully")


def get_model_info(model) -> Dict[str, Any]:
    """
    Get information about a model.

    Args:
        model: Hugging Face model

    Returns:
        Dict with model information
    """
    info = {
        "num_parameters": model.num_parameters(),
        "num_trainable_parameters": model.num_parameters(only_trainable=True),
        "model_size_gb": model.num_parameters() * 4 / (1024**3),  # Assuming float32
    }

    # Check if it's a PEFT model
    if hasattr(model, 'peft_config'):
        info["is_peft_model"] = True
        for name, config in model.peft_config.items():
            info[f"peft_{name}_rank"] = config.r
            info[f"peft_{name}_alpha"] = config.lora_alpha
    else:
        info["is_peft_model"] = False

    return info


def print_model_info(model):
    """Print model information."""
    info = get_model_info(model)

    print("=" * 60)
    print("Model Information")
    print("=" * 60)
    print(f"  Total parameters: {info['num_parameters']:,}")
    print(f"  Trainable parameters: {info['num_trainable_parameters']:,}")

    if info['is_peft_model']:
        print(f"  Type: PEFT (LoRA)")
        for key, value in info.items():
            if key.startswith('peft_'):
                print(f"  {key}: {value}")
    else:
        print(f"  Type: Base model")

    print(f"  Estimated size: {info['model_size_gb']:.2f} GB")
    print("=" * 60)


def count_parameters(model) -> tuple[int, int]:
    """
    Count total and trainable parameters.

    Args:
        model: PyTorch model

    Returns:
        Tuple of (total_params, trainable_params)
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def clear_cache():
    """Clear GPU cache."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print("GPU cache cleared")


def main():
    """Test model utilities."""
    print("Testing Model Utilities")
    print("=" * 50)

    print("\nAvailable functions:")
    print("  - load_base_model(): Load Nemotron base model")
    print("  - load_model_with_adapter(): Load model with LoRA adapter")
    print("  - merge_adapter(): Merge adapter into base model")
    print("  - save_adapter_only(): Save only adapter")
    print("  - get_model_info(): Get model information")
    print("  - clear_cache(): Clear GPU cache")

    print("\nNote: These functions require GPU memory to load the model.")
    print("For testing, ensure you have sufficient GPU VRAM.")

    print("\nDone!")


if __name__ == '__main__':
    main()
