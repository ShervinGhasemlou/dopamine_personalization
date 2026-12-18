import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM


torch.set_num_threads(1)


def make_backbone(family="llama"):
    torch.manual_seed(17)
    config_cls, model_cls = {
        "llama": (LlamaConfig, LlamaForCausalLM),
        "qwen2": (Qwen2Config, Qwen2ForCausalLM),
    }[family]
    config = config_cls(
        vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
        max_position_embeddings=128, pad_token_id=0, bos_token_id=1,
        eos_token_id=None, attention_dropout=0.0,
    )
    config._attn_implementation = "eager"
    return model_cls(config).eval()


@pytest.fixture(params=["llama", "qwen2"])
def base(request):
    return make_backbone(request.param)
