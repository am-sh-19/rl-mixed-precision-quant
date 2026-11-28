import pytest


@pytest.fixture
def tiny_llama():
    """Builder for a tiny random HF Llama (real module names). Skips the test without transformers."""

    def build(layers: int = 3, hidden: int = 256, inter: int = 512):
        torch = pytest.importorskip("torch")
        transformers = pytest.importorskip("transformers")
        torch.manual_seed(0)
        cfg = transformers.LlamaConfig(
            vocab_size=200,
            hidden_size=hidden,
            intermediate_size=inter,
            num_hidden_layers=layers,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=128,
        )
        return transformers.LlamaForCausalLM(cfg).eval()

    return build
