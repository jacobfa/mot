"""
Mixture of Thoughts (MoT) Framework
Main implementation for orchestrating multiple LLMs with sparse top-k routing.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Dict, Tuple, Any
from dataclasses import dataclass
import math
from transformers import AutoModel, AutoTokenizer, PreTrainedModel
from sentence_transformers import SentenceTransformer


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


class ExpertWrapper:
    """Wrapper for individual expert models with stack-based partitioning."""
    
    def __init__(self, model: PreTrainedModel, expert_id: int, num_stacks: int):
        self.model = model
        self.expert_id = expert_id
        self.num_stacks = num_stacks
        self.hidden_dim = model.config.hidden_size
        
        # Determine layer partitioning for stacks
        if hasattr(model, 'transformer'):
            # GPT-style models
            self.layers = model.transformer.h
        elif hasattr(model, 'model') and hasattr(model.model, 'layers'):
            # LLaMA-style models
            self.layers = model.model.layers
        elif hasattr(model, 'encoder') and hasattr(model.encoder, 'layer'):
            # BERT-style models
            self.layers = model.encoder.layer
        else:
            raise ValueError(f"Unsupported model architecture for expert {expert_id}")
        
        self.num_layers = len(self.layers)
        self.stack_size = math.ceil(self.num_layers / num_stacks)
        
        # Freeze the model parameters
        for param in self.model.parameters():
            param.requires_grad = False
    
    def get_stack_boundaries(self) -> List[Tuple[int, int]]:
        """Get layer indices for each stack."""
        boundaries = []
        for i in range(self.num_stacks):
            start = i * self.stack_size
            end = min((i + 1) * self.stack_size, self.num_layers)
            boundaries.append((start, end))
        return boundaries
    
    def forward_through_stack(
        self, 
        hidden_states: torch.Tensor,
        stack_idx: int,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs
    ) -> torch.Tensor:
        """Forward pass through a specific stack of layers."""
        start, end = self.get_stack_boundaries()[stack_idx]
        
        # Process through layers in the stack
        for layer_idx in range(start, end):
            layer = self.layers[layer_idx]
            
            # Handle different model architectures
            if hasattr(layer, 'forward'):
                layer_outputs = layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    **kwargs
                )
                # Extract hidden states from output
                if isinstance(layer_outputs, tuple):
                    hidden_states = layer_outputs[0]
                else:
                    hidden_states = layer_outputs
            else:
                raise ValueError(f"Layer {layer_idx} doesn't have forward method")
        
        return hidden_states


class SparseRouter(nn.Module):
    """Sparse top-k router for expert selection."""
    
    def __init__(self, input_dim: int, num_experts: int, config: MoTConfig):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = config.top_k
        self.temperature = config.router_temperature
        
        # MLP for scoring experts
        self.router_mlp = nn.Sequential(
            nn.Linear(input_dim, config.router_hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout_rate),
            nn.Linear(config.router_hidden_dim, config.router_hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout_rate),
            nn.Linear(config.router_hidden_dim, num_experts)
        )
        
        # Initialize with small weights for stability
        for layer in self.router_mlp:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, mean=0.0, std=0.02)
                nn.init.zeros_(layer.bias)
    
    def forward(
        self, 
        prompt_embedding: torch.Tensor,
        return_scores: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Route to top-k experts based on prompt embedding.
        
        Args:
            prompt_embedding: [batch_size, input_dim] tensor
            return_scores: Whether to return all expert scores
            
        Returns:
            active_experts: [batch_size, top_k] indices of selected experts
            expert_weights: [batch_size, top_k] weights for selected experts
            primary_expert: Index of the primary expert (highest scoring)
        """
        # Score all experts
        scores = self.router_mlp(prompt_embedding)  # [batch_size, num_experts]
        
        # Apply temperature scaling
        scores = scores / self.temperature
        
        # Get top-k experts
        top_k_scores, top_k_indices = torch.topk(scores, self.top_k, dim=-1)
        
        # Softmax normalization over selected experts
        expert_weights = F.softmax(top_k_scores, dim=-1)
        
        # Primary expert is the highest scoring one
        primary_expert = top_k_indices[:, 0]
        
        if return_scores:
            return top_k_indices, expert_weights, primary_expert, scores
        
        return top_k_indices, expert_weights, primary_expert
    
    def compute_load_balancing_loss(self, expert_indices: torch.Tensor) -> torch.Tensor:
        """
        Compute load balancing loss to encourage uniform expert utilization.
        
        Args:
            expert_indices: [batch_size, top_k] indices of selected experts
        """
        batch_size = expert_indices.size(0)
        
        # Count frequency of each expert
        expert_counts = torch.zeros(self.num_experts, device=expert_indices.device)
        for i in range(self.num_experts):
            expert_counts[i] = (expert_indices == i).float().sum()
        
        # Normalize by batch size
        expert_freq = expert_counts / (batch_size * self.top_k)
        
        # Compute coefficient of variation
        mean_freq = expert_freq.mean()
        std_freq = expert_freq.std()
        cv = std_freq / (mean_freq + 1e-8)
        
        return cv ** 2
    
    def compute_entropy_loss(self, scores: torch.Tensor) -> torch.Tensor:
        """
        Compute entropy regularization to encourage exploration.
        
        Args:
            scores: [batch_size, num_experts] raw router scores
        """
        probs = F.softmax(scores / self.temperature, dim=-1)
        log_probs = F.log_softmax(scores / self.temperature, dim=-1)
        entropy = -(probs * log_probs).sum(dim=-1).mean()
        
        # We want to maximize entropy (minimize negative entropy)
        return -entropy


class InteractionLayer(nn.Module):
    """Cross-attention based interaction layer for expert communication."""
    
    def __init__(self, expert_dims: List[int], config: MoTConfig):
        super().__init__()
        self.shared_dim = config.shared_dim
        self.num_heads = config.interaction_heads
        self.head_dim = self.shared_dim // self.num_heads
        
        # Projection layers for each expert to shared space
        self.expert_projections = nn.ModuleList([
            nn.Linear(dim, self.shared_dim) for dim in expert_dims
        ])
        
        # Cross-attention components
        self.q_proj = nn.Linear(self.shared_dim, self.shared_dim)
        self.k_proj = nn.Linear(self.shared_dim, self.shared_dim)
        self.v_proj = nn.Linear(self.shared_dim, self.shared_dim)
        self.out_proj = nn.Linear(self.shared_dim, self.shared_dim)
        
        # Back-projection layers for each expert
        self.back_projections = nn.ModuleList([
            nn.Linear(self.shared_dim, dim) for dim in expert_dims
        ])
        
        # Residual paths for non-primary experts
        self.residual_projections = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.shared_dim, self.shared_dim),
                nn.ReLU(),
                nn.Dropout(config.dropout_rate),
                nn.Linear(self.shared_dim, self.shared_dim)
            ) for _ in expert_dims
        ])
        
        self.dropout = nn.Dropout(config.dropout_rate)
        self.layer_norm = nn.LayerNorm(self.shared_dim)
    
    def forward(
        self,
        expert_hidden_states: List[torch.Tensor],
        active_experts: torch.Tensor,
        primary_expert: int,
        attention_mask: Optional[torch.Tensor] = None
    ) -> List[torch.Tensor]:
        """
        Perform inter-expert communication.
        
        Args:
            expert_hidden_states: List of hidden states from each expert
            active_experts: Indices of active experts
            primary_expert: Index of primary expert
            attention_mask: Optional attention mask
            
        Returns:
            Updated hidden states for each expert
        """
        batch_size = expert_hidden_states[0].size(0)
        seq_len = expert_hidden_states[0].size(1)
        
        # Project all active experts to shared space
        projected_states = []
        for idx in active_experts[0]:  # Assuming batch_size=1 for simplicity
            idx = idx.item()
            proj = self.expert_projections[idx](expert_hidden_states[idx])
            projected_states.append(proj)
        
        # Primary expert performs cross-attention
        primary_idx = primary_expert[0].item()
        primary_proj = self.expert_projections[primary_idx](
            expert_hidden_states[primary_idx]
        )
        
        # Queries from primary expert
        Q = self.q_proj(primary_proj).view(
            batch_size, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)
        
        # Keys and values from all active experts
        all_states = torch.cat(projected_states, dim=1)  # Concatenate along sequence
        K = self.k_proj(all_states).view(
            batch_size, -1, self.num_heads, self.head_dim
        ).transpose(1, 2)
        V = self.v_proj(all_states).view(
            batch_size, -1, self.num_heads, self.head_dim
        ).transpose(1, 2)
        
        # Compute attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        if attention_mask is not None:
            # Expand mask for concatenated keys/values
            expanded_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            expanded_mask = expanded_mask.expand(
                batch_size, self.num_heads, seq_len, K.size(-2)
            )
            scores = scores.masked_fill(expanded_mask == 0, -1e9)
        
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention
        attn_output = torch.matmul(attn_weights, V)
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.shared_dim
        )
        attn_output = self.out_proj(attn_output)
        attn_output = self.layer_norm(attn_output + primary_proj)
        
        # Update hidden states
        updated_states = []
        for i, idx in enumerate(active_experts[0]):
            idx = idx.item()
            if idx == primary_idx:
                # Primary expert gets attention output
                back_proj = self.back_projections[idx](attn_output)
                updated = expert_hidden_states[idx] + back_proj
            else:
                # Other experts get residual path
                proj = projected_states[i]
                residual = self.residual_projections[idx](proj)
                back_proj = self.back_projections[idx](residual)
                updated = expert_hidden_states[idx] + back_proj
            
            updated_states.append(updated)
        
        return updated_states


class MixtureOfThoughts(nn.Module):
    """Main Mixture of Thoughts framework."""
    
    def __init__(
        self,
        expert_models: List[PreTrainedModel],
        tokenizers: List[AutoTokenizer],
        config: MoTConfig
    ):
        super().__init__()
        self.config = config
        self.num_experts = len(expert_models)
        
        # Wrap expert models
        self.experts = [
            ExpertWrapper(model, i, config.num_stacks)
            for i, model in enumerate(expert_models)
        ]
        self.tokenizers = tokenizers
        
        # Get expert dimensions
        expert_dims = [expert.hidden_dim for expert in self.experts]
        
        # Initialize DeBERTa-v3 sentence encoder
        # Using the model specified in config (defaults to DeBERTa-v3-large)
        # For DeBERTa-v3, we need to wrap it with sentence-transformers
        
        if 'deberta-v3' in config.sentence_encoder_model.lower():
            # For raw DeBERTa models, use sentence-transformers wrapper
            # This adds pooling and normalization layers
            from sentence_transformers import models
            
            # Load DeBERTa-v3 model and tokenizer
            word_embedding_model = models.Transformer(
                config.sentence_encoder_model,
                max_seq_length=512
            )
            
            # Add pooling layer (mean pooling over token embeddings)
            pooling_model = models.Pooling(
                word_embedding_model.get_word_embedding_dimension(),
                pooling_mode_mean_tokens=True,
                pooling_mode_cls_token=False,
                pooling_mode_max_tokens=False
            )
            
            # Create the sentence transformer model
            self.sentence_encoder = SentenceTransformer(
                modules=[word_embedding_model, pooling_model]
            )
            print(f"Initialized DeBERTa-v3 sentence encoder: {config.sentence_encoder_model}")
        else:
            # Use pre-trained sentence-transformers model directly
            self.sentence_encoder = SentenceTransformer(config.sentence_encoder_model)
            print(f"Loaded sentence encoder: {config.sentence_encoder_model}")
        
        # Get the output dimension of the sentence encoder (1024 for DeBERTa-v3-large based models)
        sentence_encoder_dim = self.sentence_encoder.get_sentence_embedding_dimension()
        
        # Initialize router with sentence encoder output dimension
        self.router = SparseRouter(sentence_encoder_dim, self.num_experts, config)
        
        # Initialize interaction layers for each stack
        self.interaction_layers = nn.ModuleList([
            InteractionLayer(expert_dims, config)
            for _ in range(config.num_stacks)
        ])
        
        # Optional: Auxiliary readout heads for non-primary experts
        if config.enable_auxiliary_loss:
            vocab_sizes = [
                model.config.vocab_size for model in expert_models
            ]
            self.auxiliary_heads = nn.ModuleList([
                nn.Linear(dim, vocab_size)
                for dim, vocab_size in zip(expert_dims, vocab_sizes)
            ])
    
    def encode_prompt(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        expert_idx: int = 0
    ) -> torch.Tensor:
        """
        Encode input prompt to fixed-dimensional representation using DeBERTa-v3.
        
        Args:
            input_ids: Token IDs from tokenizer [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            expert_idx: Index of expert tokenizer to use for decoding (default: 0)
            
        Returns:
            prompt_repr: Fixed-dimensional prompt representation [batch_size, encoder_dim]
        """
        # Get the tokenizer for decoding
        tokenizer = self.tokenizers[expert_idx]
        
        # Convert input_ids to text
        # Handle batch processing
        if len(input_ids.shape) == 2:
            # Batch of sequences
            texts = []
            for i in range(input_ids.shape[0]):
                # Use attention mask to only decode valid tokens
                valid_length = attention_mask[i].sum().item()
                valid_ids = input_ids[i][:valid_length]
                text = tokenizer.decode(valid_ids, skip_special_tokens=True)
                texts.append(text)
        else:
            # Single sequence
            valid_length = attention_mask.sum().item()
            valid_ids = input_ids[:valid_length]
            texts = [tokenizer.decode(valid_ids, skip_special_tokens=True)]
        
        # Use DeBERTa-v3 sentence encoder to get embeddings
        # The sentence_encoder handles batching internally and returns tensor on same device
        device = input_ids.device
        prompt_repr = self.sentence_encoder.encode(
            texts, 
            convert_to_tensor=True,
            device=device.type if device.type != 'cpu' else None
        )
        
        return prompt_repr
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        return_dict: bool = True
    ) -> Dict[str, Any]:
        """
        Forward pass through MoT framework.
        
        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            labels: Target labels for training [batch_size, seq_len]
            return_dict: Whether to return dictionary output
            
        Returns:
            Dictionary containing loss, logits, and auxiliary information
        """
        batch_size = input_ids.size(0)
        
        # Step 1: Encode prompt and route to experts
        prompt_repr = self.encode_prompt(input_ids, attention_mask)
        active_experts, expert_weights, primary_expert, all_scores = self.router(
            prompt_repr, return_scores=True
        )
        
        # Step 2: Initialize hidden states for all experts
        expert_hidden_states = []
        for expert in self.experts:
            if hasattr(expert.model, 'get_input_embeddings'):
                embed_layer = expert.model.get_input_embeddings()
                hidden_states = embed_layer(input_ids)
                expert_hidden_states.append(hidden_states)
        
        # Step 3: Process through stacks with interaction
        for stack_idx in range(self.config.num_stacks):
            # Forward through stack for active experts
            updated_states = []
            for i, expert_idx in enumerate(active_experts[0]):  # Assuming batch_size=1
                expert_idx = expert_idx.item()
                expert = self.experts[expert_idx]
                
                # Process through stack
                hidden = expert.forward_through_stack(
                    expert_hidden_states[expert_idx],
                    stack_idx,
                    attention_mask=attention_mask
                )
                updated_states.append(hidden)
                expert_hidden_states[expert_idx] = hidden
            
            # Inter-expert communication
            if stack_idx < self.config.num_stacks - 1:  # No interaction after last stack
                interaction_output = self.interaction_layers[stack_idx](
                    expert_hidden_states,
                    active_experts,
                    primary_expert,
                    attention_mask
                )
                
                # Update hidden states with interaction output
                for i, expert_idx in enumerate(active_experts[0]):
                    expert_idx = expert_idx.item()
                    expert_hidden_states[expert_idx] = interaction_output[i]
        
        # Step 4: Generate output from primary expert
        primary_idx = primary_expert[0].item()
        primary_expert_model = self.experts[primary_idx].model
        primary_hidden = expert_hidden_states[primary_idx]
        
        # Get logits from primary expert's LM head
        if hasattr(primary_expert_model, 'lm_head'):
            logits = primary_expert_model.lm_head(primary_hidden)
        elif hasattr(primary_expert_model, 'cls'):
            logits = primary_expert_model.cls(primary_hidden)
        else:
            raise ValueError("Primary expert doesn't have output head")
        
        # Compute losses if labels provided
        total_loss = None
        if labels is not None:
            # Primary language modeling loss
            loss_fct = nn.CrossEntropyLoss()
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            lm_loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )
            
            # Router regularization losses
            entropy_loss = self.router.compute_entropy_loss(all_scores)
            balance_loss = self.router.compute_load_balancing_loss(active_experts)
            
            # Auxiliary expert losses
            aux_loss = torch.tensor(0.0, device=logits.device)
            if self.config.enable_auxiliary_loss:
                for expert_idx in active_experts[0]:
                    expert_idx = expert_idx.item()
                    if expert_idx != primary_idx:
                        aux_logits = self.auxiliary_heads[expert_idx](
                            expert_hidden_states[expert_idx]
                        )
                        aux_shift_logits = aux_logits[..., :-1, :].contiguous()
                        current_aux_loss = loss_fct(
                            aux_shift_logits.view(-1, aux_shift_logits.size(-1)),
                            shift_labels.view(-1)
                        )
                        aux_loss = aux_loss + current_aux_loss
                
                aux_loss = aux_loss / (active_experts.size(1) - 1)  # Average over non-primary
            
            # Combine losses
            total_loss = (
                lm_loss +
                0.01 * entropy_loss +
                0.01 * balance_loss +
                0.1 * aux_loss
            )
        
        if return_dict:
            return {
                'loss': total_loss,
                'logits': logits,
                'active_experts': active_experts,
                'expert_weights': expert_weights,
                'primary_expert': primary_expert,
                'router_scores': all_scores,
                'hidden_states': expert_hidden_states
            }
        
        return (total_loss, logits)
    
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        max_length: int = 100,
        temperature: float = 1.0,
        top_p: float = 0.9,
        **kwargs
    ) -> torch.Tensor:
        """
        Generate text using MoT framework.
        Routes once and uses primary expert for generation.
        """
        # Get routing decision
        prompt_repr = self.encode_prompt(input_ids, attention_mask)
        active_experts, expert_weights, primary_expert = self.router(prompt_repr)
        
        # Use primary expert for generation
        primary_idx = primary_expert[0].item()
        primary_model = self.experts[primary_idx].model
        
        # Forward pass through MoT to enrich hidden states
        with torch.no_grad():
            outputs = self.forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True
            )
        
        # Use primary expert's generate method with enriched context
        generated = primary_model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=max_length,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            **kwargs
        )
        
        return generated
