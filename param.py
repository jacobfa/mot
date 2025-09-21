"""
Parameter counter for MoT (Mixture of Thoughts) model components.
This script counts the parameters for the baseline model and each MoT component.
"""

import json
import torch
import torch.nn as nn
from transformers import AutoConfig
from dataclasses import dataclass


@dataclass
class MoTConfig:
    """Configuration for Mixture of Thoughts framework."""
    num_stacks: int = 4  # Q in the paper
    top_k: int = 3  # K experts to activate
    shared_dim: int = 768  # Dimension of shared representation space
    router_hidden_dim: int = 256  # Hidden dimension for router MLP
    router_temperature: float = 1.0  # Temperature for router softmax
    enable_auxiliary_loss: bool = True  # Whether to use auxiliary expert losses
    interaction_heads: int = 8  # Number of attention heads in interaction layers
    dropout_rate: float = 0.1
    sentence_encoder_model: str = 'microsoft/deberta-v3-large'  # Sentence encoder model


def count_parameters(model):
    """Count total and trainable parameters in a model."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def format_params(num):
    """Format parameter count for readability."""
    if num >= 1e9:
        return f"{num/1e9:.2f}B"
    elif num >= 1e6:
        return f"{num/1e6:.2f}M"
    elif num >= 1e3:
        return f"{num/1e3:.2f}K"
    else:
        return str(num)


def load_config(config_path='configs/routerdc_mot_config.json'):
    """Load configuration from JSON file."""
    with open(config_path, 'r') as f:
        config = json.load(f)
    return config


def get_model_hidden_dim(model_name):
    """Get the hidden dimension of a model from its config."""
    try:
        config = AutoConfig.from_pretrained(model_name)
        if hasattr(config, 'hidden_size'):
            return config.hidden_size
        elif hasattr(config, 'd_model'):
            return config.d_model
        else:
            print(f"Warning: Could not determine hidden size for {model_name}, using default 4096")
            return 4096
    except Exception as e:
        print(f"Warning: Could not load config for {model_name}: {e}")
        # Default sizes based on model names
        if "7B" in model_name or "7b" in model_name or "Mistral" in model_name:
            return 4096
        elif "8B" in model_name or "8b" in model_name or "Llama-3" in model_name:
            return 4096
        else:
            return 4096


def get_model_vocab_size(model_name):
    """Get the vocabulary size of a model from its config."""
    try:
        config = AutoConfig.from_pretrained(model_name)
        return config.vocab_size
    except Exception as e:
        print(f"Warning: Could not load config for {model_name}: {e}")
        # Default vocab sizes
        if "Llama-3" in model_name:
            return 128256  # Llama 3 vocab size
        else:
            return 32000  # Common vocab size for many models


def count_baseline_params(expert_models):
    """Count parameters of baseline expert models."""
    print("\n" + "="*60)
    print("BASELINE MODEL PARAMETERS")
    print("="*60)
    
    total_baseline_params = 0
    
    for i, model_name in enumerate(expert_models):
        try:
            config = AutoConfig.from_pretrained(model_name)
            
            # Estimate parameters based on config
            # This is an approximation without loading the full model
            hidden_size = get_model_hidden_dim(model_name)
            num_layers = getattr(config, 'num_hidden_layers', 32)
            intermediate_size = getattr(config, 'intermediate_size', 4 * hidden_size)
            vocab_size = get_model_vocab_size(model_name)
            num_heads = getattr(config, 'num_attention_heads', 32)
            
            # Estimate parameters for transformer model
            # Embeddings
            embedding_params = vocab_size * hidden_size
            
            # Each transformer layer has:
            # - Self-attention: 4 * hidden_size^2 (Q, K, V, O projections)
            # - FFN: 2 * hidden_size * intermediate_size
            # - Layer norms: 2 * hidden_size
            per_layer_params = (
                4 * hidden_size * hidden_size +  # Attention
                2 * hidden_size * intermediate_size +  # FFN
                2 * hidden_size  # Layer norms
            )
            
            transformer_params = num_layers * per_layer_params
            
            # Output layer (LM head)
            output_params = vocab_size * hidden_size
            
            # Total
            model_params = embedding_params + transformer_params + output_params
            
            total_baseline_params += model_params
            
            print(f"\nExpert {i+1}: {model_name}")
            print(f"  Hidden size: {hidden_size}")
            print(f"  Num layers: {num_layers}")
            print(f"  Vocab size: {vocab_size}")
            print(f"  Estimated parameters: {format_params(model_params)}")
            
        except Exception as e:
            print(f"\nExpert {i+1}: {model_name}")
            print(f"  Error loading config: {e}")
            # Use a default estimate
            model_params = 7e9 if "7B" in model_name or "7b" in model_name else 8e9
            total_baseline_params += model_params
            print(f"  Using default estimate: {format_params(model_params)}")
    
    print(f"\nTotal baseline parameters (all experts): {format_params(total_baseline_params)}")
    return total_baseline_params


def count_sentence_encoder_params(encoder_model_name):
    """Count parameters of the sentence encoder."""
    print("\n" + "="*60)
    print("SENTENCE ENCODER PARAMETERS")
    print("="*60)
    
    print(f"Model: {encoder_model_name}")
    
    # Use estimates based on known models
    if 'deberta-v3-large' in encoder_model_name.lower():
        # DeBERTa-v3-large has approximately 434M parameters
        total_params = 434e6
        output_dim = 1024
    elif 'deberta-v3-base' in encoder_model_name.lower():
        # DeBERTa-v3-base has approximately 184M parameters
        total_params = 184e6
        output_dim = 768
    elif 'deberta-v3-small' in encoder_model_name.lower():
        # DeBERTa-v3-small has approximately 44M parameters
        total_params = 44e6
        output_dim = 768
    else:
        # Default estimate
        total_params = 400e6
        output_dim = 1024
    
    print(f"Output dimension: {output_dim}")
    print(f"Estimated total parameters: {format_params(total_params)}")
    return total_params, output_dim


def count_router_params(sentence_encoder_dim, num_experts, mot_config):
    """Count parameters of the sparse router."""
    print("\n" + "="*60)
    print("ROUTER PARAMETERS")
    print("="*60)
    
    router_hidden_dim = mot_config['router_hidden_dim']
    
    # Router MLP has 3 layers
    # Layer 1: input_dim -> hidden_dim
    layer1_params = sentence_encoder_dim * router_hidden_dim + router_hidden_dim
    
    # Layer 2: hidden_dim -> hidden_dim
    layer2_params = router_hidden_dim * router_hidden_dim + router_hidden_dim
    
    # Layer 3: hidden_dim -> num_experts
    layer3_params = router_hidden_dim * num_experts + num_experts
    
    total_params = layer1_params + layer2_params + layer3_params
    
    print(f"Input dimension: {sentence_encoder_dim}")
    print(f"Hidden dimension: {router_hidden_dim}")
    print(f"Number of experts: {num_experts}")
    print(f"Top-k selection: {mot_config['top_k']}")
    print(f"\nLayer breakdown:")
    print(f"  Layer 1 (input->hidden): {format_params(layer1_params)}")
    print(f"  Layer 2 (hidden->hidden): {format_params(layer2_params)}")
    print(f"  Layer 3 (hidden->experts): {format_params(layer3_params)}")
    print(f"\nTotal router parameters: {format_params(total_params)}")
    
    return total_params


def count_interaction_params(expert_dims, mot_config, num_stacks):
    """Count parameters of interaction layers (excluding residual projections)."""
    print("\n" + "="*60)
    print("INTERACTION LAYERS PARAMETERS")
    print("="*60)
    
    shared_dim = mot_config['shared_dim']
    num_heads = mot_config['interaction_heads']
    
    print(f"Number of stacks: {num_stacks}")
    print(f"Shared dimension: {shared_dim}")
    print(f"Number of attention heads: {num_heads}")
    print(f"Number of experts: {len(expert_dims)}")
    
    # Count parameters for one interaction layer
    print(f"\nPer interaction layer breakdown:")
    
    # Expert projections (to shared space)
    expert_proj_params = sum(dim * shared_dim + shared_dim for dim in expert_dims)
    print(f"  Expert projections (to shared): {format_params(expert_proj_params)}")
    
    # Cross-attention components (Q, K, V, O projections)
    attention_params = 4 * (shared_dim * shared_dim + shared_dim)
    print(f"  Cross-attention (Q,K,V,O): {format_params(attention_params)}")
    
    # Back projections (from shared space)
    back_proj_params = sum(shared_dim * dim + dim for dim in expert_dims)
    print(f"  Back projections (from shared): {format_params(back_proj_params)}")
    
    # Layer norm
    layer_norm_params = 2 * shared_dim  # weight and bias
    print(f"  Layer normalization: {format_params(layer_norm_params)}")
    
    # NOTE: We're EXCLUDING residual projections as requested
    # Each residual projection has 2 linear layers: shared_dim -> shared_dim -> shared_dim
    # residual_proj_params = len(expert_dims) * 2 * (shared_dim * shared_dim + shared_dim)
    
    per_layer_params = expert_proj_params + attention_params + back_proj_params + layer_norm_params
    print(f"  Total per layer (excl. residual): {format_params(per_layer_params)}")
    
    # Total for all stacks
    total_interaction_params = num_stacks * per_layer_params
    print(f"\nTotal interaction parameters ({num_stacks} layers): {format_params(total_interaction_params)}")
    
    # Show what we're excluding
    residual_params_per_layer = len(expert_dims) * 2 * (shared_dim * shared_dim + shared_dim)
    total_residual_params = num_stacks * residual_params_per_layer
    print(f"\n[EXCLUDED] Residual projections: {format_params(total_residual_params)}")
    
    return total_interaction_params


def count_auxiliary_heads_params(expert_dims, vocab_sizes, enable_auxiliary):
    """Count parameters of auxiliary heads."""
    print("\n" + "="*60)
    print("AUXILIARY HEADS PARAMETERS")
    print("="*60)
    
    if not enable_auxiliary:
        print("Auxiliary heads disabled in config")
        return 0
    
    total_aux_params = 0
    
    for i, (dim, vocab_size) in enumerate(zip(expert_dims, vocab_sizes)):
        head_params = dim * vocab_size + vocab_size
        total_aux_params += head_params
        print(f"Expert {i+1}: {dim} -> {vocab_size} = {format_params(head_params)}")
    
    print(f"\nTotal auxiliary heads parameters: {format_params(total_aux_params)}")
    return total_aux_params


def main():
    # Load configuration
    config = load_config('configs/routerdc_mot_config.json')
    
    print("\n" + "="*80)
    print(" " * 20 + "MoT MODEL PARAMETER COUNT")
    print("="*80)
    
    # Extract configuration
    expert_models = config['expert_models']
    mot_config = config['mot_config']
    num_experts = len(expert_models)
    
    # Get expert dimensions
    expert_dims = [get_model_hidden_dim(model) for model in expert_models]
    vocab_sizes = [get_model_vocab_size(model) for model in expert_models]
    
    # 1. Count baseline parameters
    baseline_params = count_baseline_params(expert_models)
    
    # 2. Count sentence encoder parameters
    encoder_params, encoder_dim = count_sentence_encoder_params(
        mot_config['sentence_encoder_model']
    )
    
    # 3. Count router parameters
    router_params = count_router_params(encoder_dim, num_experts, mot_config)
    
    # 4. Count interaction layer parameters (excluding residual projections)
    interaction_params = count_interaction_params(
        expert_dims, mot_config, mot_config['num_stacks']
    )
    
    # 5. Count auxiliary heads parameters
    aux_params = count_auxiliary_heads_params(
        expert_dims, vocab_sizes, mot_config['enable_auxiliary_loss']
    )
    
    # Summary
    print("\n" + "="*80)
    print(" " * 30 + "SUMMARY")
    print("="*80)
    
    print("\nBASELINE MODEL:")
    print(f"  Total expert models: {format_params(baseline_params)}")
    
    print("\nMoT ADDITIONS:")
    print(f"  Sentence Encoder: {format_params(encoder_params)}")
    print(f"  Router: {format_params(router_params)}")
    print(f"  Interaction Layers: {format_params(interaction_params)}")
    print(f"  Auxiliary Heads: {format_params(aux_params)}")
    
    mot_total = encoder_params + router_params + interaction_params + aux_params
    print(f"\nTotal MoT additions: {format_params(mot_total)}")
    
    print("\nTOTAL MODEL:")
    total_params = baseline_params + mot_total
    print(f"  Baseline + MoT: {format_params(total_params)}")
    
    # Percentage breakdown
    print("\nPERCENTAGE BREAKDOWN:")
    print(f"  Baseline: {baseline_params/total_params*100:.2f}%")
    print(f"  MoT additions: {mot_total/total_params*100:.2f}%")
    print(f"    - Sentence Encoder: {encoder_params/total_params*100:.3f}%")
    print(f"    - Router: {router_params/total_params*100:.3f}%")
    print(f"    - Interaction: {interaction_params/total_params*100:.3f}%")
    print(f"    - Auxiliary Heads: {aux_params/total_params*100:.3f}%")
    
    # Note about frozen parameters
    print("\nNOTE: Expert model parameters are frozen during MoT training.")
    print("Only MoT additions are trainable.")


if __name__ == "__main__":
    main()