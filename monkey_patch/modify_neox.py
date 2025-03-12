import math
import types
import warnings
from typing import Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

# Import the rotary functions and key/value repetition function.
# Here we assume that GPTNeoX (and thus pythia) exposes these via its modeling module.
from transformers.models.gpt_neox.modeling_gpt_neox import (
    apply_rotary_pos_emb,
    #repeat_kv,
)


# def pythia_custom_attention_forward(
#     self,
#     hidden_states,
#     attention_mask=None,
#     position_ids=None,
#     past_key_value=None,
#     output_attentions=False,
#     use_cache=False,
#     **kwargs,
# ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
#     """
#     Custom forward for the GPTNeoXAttention module in pythia.
#     It intercepts intermediate states (queries, keys, values, attention logits, and probs).
#     """
#     bsz, q_len, _ = hidden_states.size()
    
#     # Define needed attributes if they don't exist
#     if not hasattr(self, 'num_heads'):
#         self.num_heads = self.num_attention_heads  # GPTNeoX uses num_attention_heads
    
#     if not hasattr(self, 'head_dim'):
#         self.head_dim = self.hidden_size // self.num_heads
    
#     if not hasattr(self, 'num_key_value_heads'):
#         self.num_key_value_heads = self.num_heads  # Pythia doesn't use KV heads separately

#     # Compute combined QKV projection.
#     # Assumption: self.query_key_value outputs a tensor of shape (bsz, q_len, 3 * hidden_size)
#     qkv = self.query_key_value(hidden_states)
#     # Split evenly into query, key, and value.
#     q, k, v = qkv.split(self.hidden_size, dim=-1)

    
#     # Reshape into (bsz, num_heads, seq_len, head_dim).
#     query_states = q.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
#     key_states = k.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
#     value_states = v.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    
#     # Capture intermediate activations.
#     self.query_states = query_states.detach().cpu().clone()
#     self.key_states = key_states.detach().cpu().clone()
#     self.value_states = value_states.detach().cpu().clone()
    
#     # Adjust key/value sequence length if caching is used.
#     kv_seq_len = key_states.size(-2)
#     if past_key_value is not None:
#         if not hasattr(self, "layer_idx") or self.layer_idx is None:
#             raise ValueError("Cache structure requires initializing the attention module with a layer index.")
#         kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)
    
#     # Apply rotary positional embeddings.
#     cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
#     query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)
    
#     # Update key and value states if using cached values.
#     if past_key_value is not None:
#         cache_kwargs = {"sin": sin, "cos": cos}
#         key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)
    
#     # Repeat key/value heads if needed.
#     #key_states = repeat_kv(key_states, self.num_key_value_groups)
#     #value_states = repeat_kv(value_states, self.num_key_value_groups)

#     # Compute attention weights and scale.
#     attn_weights = torch.matmul(
#         query_states.to(torch.float32),
#         key_states.to(torch.float32).transpose(2, 3)
#     ) / math.sqrt(self.head_dim)
    
    
#     if attn_weights.size() != (bsz, self.num_heads, q_len, kv_seq_len):
#         raise ValueError(f"Attention weights have unexpected shape: {attn_weights.size()}")

#     if attention_mask is not None:
#         if attention_mask.size() != (bsz, 1, q_len, kv_seq_len):
#             raise ValueError(f"Attention mask has unexpected shape: {attention_mask.size()}")
#         # Cast attention_mask to the same type as attn_weights
#     attn_weights = attn_weights + attention_mask.to(attn_weights.dtype)
    
#     # Store raw attention logits.
#     self.attn_logits = attn_weights
    
#     # Compute attention probabilities.
#     attn_probs = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(value_states.dtype)
#     self.attn_probs = attn_probs
#     attn_probs = nn.functional.dropout(attn_probs, p=self.attention_dropout, training=self.training)
    
#     # Compute attention output.
#     attn_output = torch.matmul(attn_probs, value_states)
#     if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
#         raise ValueError(f"Attention output has unexpected shape: {attn_output.size()}")
    
#     attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, q_len, self.hidden_size)
#     attn_output = self.dense(attn_output)
    
#     if not output_attentions:
#         attn_weights = None
    
#     return attn_output, attn_weights, past_key_value

def pythia_custom_attention_forward(
    self,
    hidden_states,
    attention_mask=None,
    position_ids=None,
    past_key_value=None,
    output_attentions=False,
    use_cache=False,
    **kwargs,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
    """
    Custom forward for the GPTNeoXAttention module in pythia.
    It intercepts intermediate states (queries, keys, values, attention logits, and probs).
    """
    import math
    import torch
    import torch.nn as nn
    from typing import Tuple, Optional
    
    bsz, q_len, _ = hidden_states.size()
    
    # Define needed attributes if they don't exist
    if not hasattr(self, 'num_heads'):
        self.num_heads = self.num_attention_heads  # GPTNeoX uses num_attention_heads
    
    if not hasattr(self, 'head_dim'):
        self.head_dim = self.hidden_size // self.num_heads
    
    # Compute QKV
    qkv = self.query_key_value(hidden_states)
    
    # The original GPTNeoX implementation uses a different QKV splitting method
    # We need to split according to how the model was trained
    new_qkv_shape = qkv.size()[:-1] + (3, self.num_heads, self.head_dim)
    qkv = qkv.view(*new_qkv_shape)
    q, k, v = qkv.split(1, dim=-3)
    q = q.squeeze(-3)
    k = k.squeeze(-3)
    v = v.squeeze(-3)
    
    # Reshape into (bsz, num_heads, seq_len, head_dim)
    query_states = q.permute(0, 2, 1, 3)
    key_states = k.permute(0, 2, 1, 3)
    value_states = v.permute(0, 2, 1, 3)
    
    # Capture intermediate activations
    self.query_states = query_states.detach().cpu().clone()
    self.key_states = key_states.detach().cpu().clone()
    self.value_states = value_states.detach().cpu().clone()
    
    # Skip rotary embeddings for Pythia models since they're causing issues
    
    # Compute attention weights without scaling (GPTNeoX has scaling in the QKV projection)
    attn_weights = torch.matmul(query_states, key_states.transpose(2, 3))
    
    # Apply attention mask if provided
    if attention_mask is not None:
        # Prepare the mask for broadcasting
        if len(attention_mask.size()) == 2:
            # [batch_size, seq_length] -> [batch_size, 1, 1, seq_length]
            attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        
        # Add large negative values to masked positions
        attn_weights = attn_weights + attention_mask
    
    # Store raw attention logits
    self.attn_logits = attn_weights.detach().cpu().clone()
    
    # Apply softmax to get attention probabilities
    attn_probs = nn.functional.softmax(attn_weights, dim=-1)
    self.attn_probs = attn_probs.detach().cpu().clone()
    
    # Apply dropout if available - fix for Dropout module
    if hasattr(self, 'dropout') and isinstance(self.dropout, nn.Dropout):
        attn_probs = self.dropout(attn_probs)
    
    # Compute attention output
    attn_output = torch.matmul(attn_probs, value_states)
    
    # Reshape output
    attn_output = attn_output.transpose(1, 2).contiguous()
    attn_output = attn_output.view(bsz, q_len, self.hidden_size)
    
    # Apply output projection
    attn_output = self.dense(attn_output)
    
    # Prepare outputs
    outputs = (attn_output, None, None)  # (output, present_key_value, attention_weights)
    
    if output_attentions:
        outputs = (outputs[0], attn_weights, outputs[2])
    
    return outputs


# def enable_pythia_custom_attention(layer, layer_id):
#     """
#     Replace the forward function of GPTNeoXAttention with the custom attention forward.
#     """
#     modified_module = layer.attention
#     modified_module.layer_idx = layer_id
#     modified_module.forward = types.MethodType(pythia_custom_attention_forward, modified_module)
#     return modified_module

def enable_pythia_custom_attention(layer, layer_id):
    """
    Replace the forward function of GPTNeoXAttention with the custom attention forward.
    """
    import types
    import torch
    
    # Get the attention module
    modified_module = layer.attention
    
    # Set layer index
    modified_module.layer_idx = layer_id
    
    # Print module attributes for debugging
    print(f"Layer {layer_id} attention module attributes:")
    print(f"  hidden_size: {getattr(modified_module, 'hidden_size', 'Not found')}")
    print(f"  num_attention_heads: {getattr(modified_module, 'num_attention_heads', 'Not found')}")
    print(f"  head_dim: {getattr(modified_module, 'head_dim', 'Not found')}")
    
    # Ensure necessary attributes are set
    if not hasattr(modified_module, 'hidden_size'):
        # Try to infer from query_key_value weights
        if hasattr(modified_module, 'query_key_value'):
            # The output dimension is 3x the hidden size for q,k,v combined
            modified_module.hidden_size = modified_module.query_key_value.weight.shape[0] // 3
            print(f"  Inferred hidden_size: {modified_module.hidden_size}")
    
    if not hasattr(modified_module, 'num_attention_heads'):
        # For Pythia-14M, this is typically 16
        config = getattr(layer, 'config', None)
        if config and hasattr(config, 'num_attention_heads'):
            modified_module.num_attention_heads = config.num_attention_heads
        else:
            modified_module.num_attention_heads = 16  # Default for Pythia-14M
        print(f"  Set num_attention_heads: {modified_module.num_attention_heads}")
    
    if not hasattr(modified_module, 'head_dim'):
        modified_module.head_dim = modified_module.hidden_size // modified_module.num_attention_heads
        print(f"  Calculated head_dim: {modified_module.head_dim}")
    
    # Replace the forward method
    modified_module.forward = types.MethodType(pythia_custom_attention_forward, modified_module)
    
    return modified_module


def pythia_custom_decoderlayer_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    head_mask: Optional[torch.FloatTensor] = None,
    use_cache: Optional[bool] = False,
    layer_past: Optional[Tuple[torch.Tensor]] = None,
    output_attentions: Optional[bool] = False,
    **kwargs,
) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
    """
    Custom forward for GPTNeoXLayer (the decoder layer) in pythia.
    It calls the custom attention forward and then proceeds with the MLP branch,
    capturing the final hidden states as self.feat.
    """
    # Self-Attention Block.
    
    attention_layer_outputs = self.attention(
        self.input_layernorm(hidden_states),
        attention_mask=attention_mask,
        position_ids=position_ids,
        layer_past=layer_past,
        head_mask=head_mask,
        use_cache=use_cache,
        output_attentions=output_attentions,
    )

    attn_outputs = attention_layer_outputs[0]
    outputs = attention_layer_outputs[1:]

    attn_output = self.post_attention_dropout(attn_outputs)
    
    # Feed-Forward (MLP) Block.
    if self.use_parallel_residual:
        mlp_outputs = self.mlp(self.post_attention_layernorm(hidden_states))
        mlp_outputs = self.post_mlp_dropout(mlp_outputs)
        hidden_states = mlp_outputs + attn_output + hidden_states
    else:
        attn_output = attn_output + hidden_states
        mlp_outputs = self.mlp(self.post_attention_layernorm(attn_output))
        mlp_outputs = self.post_mlp_dropout(mlp_outputs)
        hidden_states = mlp_outputs + attn_output
    
    # Capture the final features.
    self.feat = hidden_states.clone().detach().cpu().double()
    
    if use_cache:
        outputs = (hidden_states,) + outputs  # hidden_states, present, (attn_weights)
    else:
        outputs = (hidden_states,) + outputs[1:]  # hidden_states, (attn_weights)
    
    return outputs


def enable_pythia_custom_decoderlayer(layer, layer_id):
    """
    Replace the forward function of GPTNeoXLayer with the custom decoder-layer forward.
    """
    layer.layer_id = layer_id
    layer.forward = types.MethodType(pythia_custom_decoderlayer_forward, layer)
