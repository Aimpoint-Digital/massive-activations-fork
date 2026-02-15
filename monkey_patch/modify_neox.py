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


def pythia_custom_attention_forward(
    self,
    hidden_states,
    attention_mask=None,
    position_ids=None,
    head_mask=None,
    layer_past=None,
    output_attentions=False,
    use_cache=False,
    cache_position=None,
    position_embeddings=None,
    **kwargs,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
    """
    Custom forward for the GPTNeoXAttention module in pythia.
    It intercepts intermediate states (queries, keys, values, attention logits, and probs).
    """
    bsz, q_len, _ = hidden_states.size()
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, 3 * self.head_size)

    # Compute combined QKV projection and split.
    qkv = self.query_key_value(hidden_states).view(hidden_shape).transpose(1, 2)
    query_states, key_states, value_states = qkv.chunk(3, dim=-1)
    
    # Capture intermediate activations.
    self.query_states = query_states.detach().cpu().clone()
    self.key_states = key_states.detach().cpu().clone()
    self.value_states = value_states.detach().cpu().clone()
    
    # Adjust key/value sequence length if caching is used.
    if position_embeddings is None:
        if hasattr(self, "rotary_emb"):
            kv_seq_len = key_states.size(-2)
            if layer_past is not None and hasattr(layer_past, "get_usable_length"):
                if not hasattr(self, "layer_idx") or self.layer_idx is None:
                    raise ValueError("Cache structure requires initializing the attention module with a layer index.")
                kv_seq_len += layer_past.get_usable_length(kv_seq_len, self.layer_idx)
            try:
                cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
            except TypeError:
                cos, sin = self.rotary_emb(value_states, position_ids)
        else:
            raise ValueError(
                "position_embeddings must be provided for GPTNeoXAttention with this transformers version."
            )
    else:
        cos, sin = position_embeddings

    # Apply rotary positional embeddings.
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

    # Update key and value states if using cached values.
    if layer_past is not None and hasattr(layer_past, "update"):
        cache_kwargs = {"sin": sin, "cos": cos}
        if cache_position is not None:
            cache_kwargs["cache_position"] = cache_position
        if hasattr(self, "rotary_ndims"):
            cache_kwargs["partial_rotation_size"] = self.rotary_ndims
        key_states, value_states = layer_past.update(key_states, value_states, self.layer_idx, cache_kwargs)

    # Compute attention weights and scale.
    attn_weights = torch.matmul(
        query_states,
        key_states.transpose(2, 3)
    ) * getattr(self, "scaling", 1.0 / math.sqrt(self.head_size))

    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask
    
    # Store raw attention logits.
    self.attn_logits = attn_weights
    
    # Compute attention probabilities.
    attn_probs = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(value_states.dtype)
    if head_mask is not None:
        attn_probs = attn_probs * head_mask
    self.attn_probs = attn_probs
    attn_probs = nn.functional.dropout(attn_probs, p=self.attention_dropout, training=self.training)
    
    # Compute attention output.
    attn_output = torch.matmul(attn_probs, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous().reshape(*input_shape, -1)
    attn_output = self.dense(attn_output)
    
    if not output_attentions:
        attn_weights = None
    
    return attn_output, attn_weights


def enable_pythia_custom_attention(layer, layer_id):
    """
    Replace the forward function of GPTNeoXAttention with the custom attention forward.
    """
    modified_module = layer.attention
    modified_module.layer_idx = layer_id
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
    cache_position: Optional[torch.LongTensor] = None,
    position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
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
        cache_position=cache_position,
        position_embeddings=position_embeddings,
        **kwargs,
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
    
    outputs = (hidden_states,)
    if output_attentions:
        outputs = outputs + (attention_layer_outputs[1],)
    
    return outputs


def enable_pythia_custom_decoderlayer(layer, layer_id):
    """
    Replace the forward function of GPTNeoXLayer with the custom decoder-layer forward.
    """
    layer.layer_id = layer_id
    layer.forward = types.MethodType(pythia_custom_decoderlayer_forward, layer)
