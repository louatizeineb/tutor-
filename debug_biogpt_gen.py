
import torch
from transformers import BioGptConfig, BioGptForCausalLM, BioGptTokenizer

def test_biogpt_generation():
    print("Initializing BioGPT with cross-attention...")
    config = BioGptConfig(
        vocab_size=1000,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=512,
        add_cross_attention=True 
    )
    
    model = BioGptForCausalLM(config)
    
    # Mock inputs
    bs = 2
    seq_len = 10
    encoder_seq_len = 5
    encoder_dim = 64
    
    input_ids = torch.randint(0, 1000, (bs, seq_len))
    image_features = torch.randn(bs, encoder_seq_len, encoder_dim)
    
    print(f"Model config add_cross_attention: {model.config.add_cross_attention}")
    
    print("Testing forward pass (should work)...")
    try:
        outputs = model(input_ids=input_ids, encoder_hidden_states=image_features)
        print("Forward pass successful.")
    except Exception as e:
        print(f"Forward pass failed: {e}")
        
    print("Testing generate (might fail)...")
    try:
        outputs = model.generate(
            input_ids=input_ids,
            encoder_hidden_states=image_features,
            max_new_tokens=5
        )
        print("Generate successful.")
    except Exception as e:
        print(f"Generate failed: {e}")
        # Inspect signature
        import inspect
        sig = inspect.signature(model.forward)
        print(f"Forward signature: {sig}")

if __name__ == "__main__":
    test_biogpt_generation()
