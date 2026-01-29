
import torch
from transformers import BioGptConfig, BioGptForCausalLM
import inspect

class BioGptForCausalLMWithCrossAttn(BioGptForCausalLM):
    def forward(self, input_ids=None, encoder_hidden_states=None, **kwargs):
        # We must explicitly list encoder_hidden_states in signature for generate() validation
        return super().forward(input_ids=input_ids, encoder_hidden_states=encoder_hidden_states, **kwargs)

def test_custom_biogpt():
    print("Testing custom BioGPT class...")
    config = BioGptConfig(
        vocab_size=1000,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=512,
        add_cross_attention=True 
    )
    
    model = BioGptForCausalLMWithCrossAttn(config)
    
    bs = 2
    # Mock inputs
    input_ids = torch.randint(0, 1000, (bs, 10))
    image_features = torch.randn(bs, 5, 64)
    
    print("Testing generate with custom class...")
    try:
        outputs = model.generate(
            input_ids=input_ids,
            encoder_hidden_states=image_features,
            max_new_tokens=5
        )
        print("Generate successful!")
    except Exception as e:
        print(f"Generate failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_custom_biogpt()
