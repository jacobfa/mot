"""
Example usage of the Mixture of Thoughts (MoT) framework.
Demonstrates how to set up and use MoT with multiple LLMs.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List, Dict, Optional
import json

from mixture_of_thoughts import MixtureOfThoughts, MoTConfig
from training import MoTTrainer
from utils import ExpertConfig, ExpertLoader, ExpertProfiler, compute_model_size


class TextDataset(Dataset):
    """Simple text dataset for demonstration."""
    
    def __init__(self, texts: List[str], tokenizer, max_length: int = 512):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # Create labels (same as input for language modeling)
        labels = encoding['input_ids'].clone()
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': labels.squeeze()
        }


def create_demo_experts():
    """
    Create a collection of diverse expert models for demonstration.
    In practice, you would use different specialized models.
    """
    expert_configs = [
        # Small general-purpose models
        ExpertConfig(
            model_name='gpt2',
            model_type='causal_lm',
            torch_dtype=torch.float32
        ),
        ExpertConfig(
            model_name='distilgpt2',
            model_type='causal_lm',
            torch_dtype=torch.float32
        ),
        # You can add more diverse models here
        # For example:
        # ExpertConfig(
        #     model_name='EleutherAI/gpt-neo-125M',
        #     model_type='causal_lm',
        #     torch_dtype=torch.float32
        # ),
        # ExpertConfig(
        #     model_name='microsoft/DialoGPT-small',
        #     model_type='causal_lm',
        #     torch_dtype=torch.float32
        # ),
    ]
    
    # Load all experts from cache
    cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
    print(f"Using cache directory: {cache_dir}")
    models, tokenizers = ExpertLoader.load_multiple_experts(
        expert_configs,
        cache_dir=cache_dir
    )
    
    return models, tokenizers


def demonstrate_inference():
    """Demonstrate MoT inference with pre-trained models."""
    print("=" * 80)
    print("Mixture of Thoughts - Inference Demo")
    print("=" * 80)
    
    # Load expert models
    print("\n1. Loading expert models...")
    expert_models, tokenizers = create_demo_experts()
    print(f"   Loaded {len(expert_models)} expert models")
    
    # Configure MoT
    config = MoTConfig(
        num_stacks=4,
        top_k=2,  # Use top-2 experts
        shared_dim=768,
        router_hidden_dim=256,
        interaction_heads=8,
        enable_auxiliary_loss=False  # Disable for inference
    )
    
    # Initialize MoT framework
    print("\n2. Initializing MoT framework...")
    mot_model = MixtureOfThoughts(
        expert_models=expert_models,
        tokenizers=tokenizers,
        config=config
    )
    
    # Print model statistics
    stats = compute_model_size(mot_model)
    print(f"   Total parameters: {stats['total_params_M']:.2f}M")
    print(f"   Trainable parameters: {stats['trainable_params_M']:.2f}M")
    print(f"   Trainable percentage: {stats['trainable_percentage']:.2f}%")
    
    # Move to device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    mot_model = mot_model.to(device)
    mot_model.eval()
    
    # Prepare input
    print("\n3. Preparing input...")
    prompt = "The future of artificial intelligence is"
    
    # Use first tokenizer for encoding (in practice, you'd handle multi-tokenizer alignment)
    tokenizer = tokenizers[0]
    inputs = tokenizer(
        prompt,
        return_tensors='pt',
        padding=True,
        truncation=True,
        max_length=512
    )
    
    input_ids = inputs['input_ids'].to(device)
    attention_mask = inputs['attention_mask'].to(device)
    
    print(f"   Input prompt: '{prompt}'")
    print(f"   Input shape: {input_ids.shape}")
    
    # Run inference
    print("\n4. Running MoT inference...")
    profiler = ExpertProfiler(len(expert_models))
    
    with torch.no_grad():
        # Forward pass through MoT
        outputs = mot_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        # Extract routing information
        active_experts = outputs['active_experts']
        expert_weights = outputs['expert_weights']
        primary_expert = outputs['primary_expert']
        router_scores = outputs['router_scores']
        
        # Update profiler
        profiler.update(active_experts, primary_expert, router_scores)
    
    print(f"   Active experts: {active_experts.cpu().tolist()}")
    print(f"   Expert weights: {expert_weights.cpu().tolist()}")
    print(f"   Primary expert: {primary_expert.cpu().item()}")
    
    # Generate text
    print("\n5. Generating text...")
    generated_ids = mot_model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_length=100,
        temperature=0.8,
        top_p=0.9,
        do_sample=True,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id
    )
    
    # Decode generated text
    generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    print(f"\n   Generated text:\n   '{generated_text}'")
    
    # Show expert statistics
    print("\n6. Expert usage statistics:")
    stats = profiler.get_statistics()
    for i, freq in enumerate(stats['selection_frequency']):
        print(f"   Expert {i}: {freq:.2%} selection rate")
    
    print("\n" + "=" * 80)


def demonstrate_training():
    """Demonstrate MoT training with a small dataset."""
    print("=" * 80)
    print("Mixture of Thoughts - Training Demo")
    print("=" * 80)
    
    # Load expert models
    print("\n1. Loading expert models...")
    expert_models, tokenizers = create_demo_experts()
    
    # Configure MoT
    config = MoTConfig(
        num_stacks=4,
        top_k=2,
        shared_dim=768,
        router_hidden_dim=256,
        interaction_heads=8,
        enable_auxiliary_loss=True,
        dropout_rate=0.1
    )
    
    # Initialize MoT framework
    print("\n2. Initializing MoT framework...")
    mot_model = MixtureOfThoughts(
        expert_models=expert_models,
        tokenizers=tokenizers,
        config=config
    )
    
    # Create sample training data
    print("\n3. Creating sample dataset...")
    train_texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is transforming the world of technology.",
        "Natural language processing enables computers to understand human language.",
        "Deep learning models have revolutionized computer vision.",
        "The future of AI lies in multimodal understanding.",
        "Transformers have become the backbone of modern NLP.",
        "Attention mechanisms allow models to focus on relevant information.",
        "Transfer learning enables models to leverage pre-trained knowledge.",
    ]
    
    # Use first tokenizer for simplicity (in practice, handle multi-tokenizer)
    tokenizer = tokenizers[0]
    train_dataset = TextDataset(train_texts, tokenizer, max_length=128)
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=2,
        shuffle=True
    )
    
    # Create validation data
    val_texts = [
        "Artificial intelligence is advancing rapidly.",
        "Neural networks learn from data patterns.",
    ]
    val_dataset = TextDataset(val_texts, tokenizer, max_length=128)
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False
    )
    
    print(f"   Training samples: {len(train_dataset)}")
    print(f"   Validation samples: {len(val_dataset)}")
    
    # Initialize trainer
    print("\n4. Setting up trainer...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    trainer = MoTTrainer(
        model=mot_model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        learning_rate=1e-4,
        warmup_steps=10,
        gradient_clip=1.0,
        device=device,
        use_wandb=False,  # Set to True if you have wandb configured
        checkpoint_dir='./checkpoints'
    )
    
    # Train for a few epochs
    print("\n5. Starting training...")
    num_epochs = 3
    trained_model = trainer.train(num_epochs=num_epochs)
    
    print("\n6. Training completed!")
    print("   Check ./checkpoints for saved model checkpoints")
    
    print("\n" + "=" * 80)


def demonstrate_expert_specialization():
    """
    Demonstrate how different experts specialize in different tasks.
    This would be more apparent with truly diverse expert models.
    """
    print("=" * 80)
    print("Mixture of Thoughts - Expert Specialization Demo")
    print("=" * 80)
    
    # Load expert models
    expert_models, tokenizers = create_demo_experts()
    
    # Configure MoT
    config = MoTConfig(
        num_stacks=4,
        top_k=2,
        shared_dim=768,
        router_hidden_dim=256,
        interaction_heads=8
    )
    
    # Initialize MoT framework
    mot_model = MixtureOfThoughts(
        expert_models=expert_models,
        tokenizers=tokenizers,
        config=config
    )
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    mot_model = mot_model.to(device)
    mot_model.eval()
    
    # Test different types of prompts
    test_prompts = [
        "Write a poem about the ocean:",
        "Solve the equation 2x + 5 = 15:",
        "Translate 'Hello world' to French:",
        "Explain quantum computing in simple terms:",
        "Write Python code to sort a list:",
        "What is the capital of France?",
    ]
    
    print("\nAnalyzing expert selection for different prompt types:\n")
    
    tokenizer = tokenizers[0]
    profiler = ExpertProfiler(len(expert_models))
    
    for prompt in test_prompts:
        # Tokenize
        inputs = tokenizer(
            prompt,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=128
        )
        
        input_ids = inputs['input_ids'].to(device)
        attention_mask = inputs['attention_mask'].to(device)
        
        # Get routing decision
        with torch.no_grad():
            outputs = mot_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True
            )
            
            active_experts = outputs['active_experts']
            expert_weights = outputs['expert_weights']
            primary_expert = outputs['primary_expert']
            router_scores = outputs['router_scores']
            
            profiler.update(active_experts, primary_expert, router_scores)
        
        print(f"Prompt: '{prompt[:50]}...'")
        print(f"  Selected experts: {active_experts.cpu().tolist()[0]}")
        print(f"  Expert weights: {[f'{w:.3f}' for w in expert_weights.cpu().tolist()[0]]}")
        print(f"  Primary expert: {primary_expert.cpu().item()}")
        print(f"  Router scores: {[f'{s:.3f}' for s in router_scores.cpu().tolist()[0]]}")
        print()
    
    # Show overall statistics
    print("\nOverall Expert Usage Statistics:")
    print("-" * 40)
    stats = profiler.get_statistics()
    
    for i in range(len(expert_models)):
        print(f"Expert {i}:")
        print(f"  Selection frequency: {stats['selection_frequency'][i]:.2%}")
        print(f"  Primary frequency: {stats['primary_frequency'][i]:.2%}")
        if 'average_scores' in stats:
            print(f"  Average score: {stats['average_scores'][i]:.3f}")
    
    print(f"\nSelection entropy: {stats['selection_entropy']:.3f}")
    print(f"Primary entropy: {stats['primary_entropy']:.3f}")
    
    # Save profiling results
    profiler.save_profile('expert_profile.json')
    
    print("\n" + "=" * 80)


def main():
    """Main function to run all demonstrations."""
    import argparse
    
    parser = argparse.ArgumentParser(description='MoT Framework Demonstration')
    parser.add_argument(
        '--demo',
        type=str,
        choices=['inference', 'training', 'specialization', 'all'],
        default='inference',
        help='Which demonstration to run'
    )
    
    args = parser.parse_args()
    
    if args.demo == 'inference' or args.demo == 'all':
        demonstrate_inference()
    
    if args.demo == 'training' or args.demo == 'all':
        demonstrate_training()
    
    if args.demo == 'specialization' or args.demo == 'all':
        demonstrate_expert_specialization()
    
    print("\nAll demonstrations completed successfully!")


if __name__ == "__main__":
    main()
