# Decoder Performance Improvement Plan

**Date:** 2025-11-27  
**Current Status:** Poor performance (BLEU-4: 0.02, ROUGE-L: 0.21)

---

## 📊 Current Problem Analysis

### Symptoms:

- **Generic outputs**: Model generates repetitive phrases like "No change" or "No acute cardiopulmonary process"
- **Low BLEU scores (0.02-0.06)**: Almost no n-gram overlap with references
- **Low Medical Term Recall (0.17)**: Missing 83% of important medical findings
- **Good Perplexity (1.26)**: Model is confident but wrong

### Root Causes:

1. **Insufficient training** or early stopping
2. **Cross-attention not properly learned**
3. **Conservative generation strategy**
4. **Possible data mismatch** between training and evaluation

---

## 🛠️ Solutions (In Priority Order)

### **SOLUTION 1: Retrain the Decoder (RECOMMENDED)**

The model likely needs more training epochs or better hyperparameters.

#### Steps:

1. **Check training logs** to see final loss values:

   ```bash
   Get-Content decoder_training.log | Select-Object -Last 100
   ```

2. **Retrain with improved settings**:

   ```bash
   python train_decoder.py --num_epochs 30 --learning_rate 1e-4 --batch_size 8
   ```

3. **Key changes to make in `train_decoder.py`**:
   - Increase epochs from 15 to 30-50
   - Add learning rate scheduling
   - Monitor validation loss more carefully
   - Add early stopping based on BLEU score, not just loss

---

### **SOLUTION 2: Improve Generation Parameters (ALREADY DONE)**

I've updated `evaluate_model.py` with better generation parameters:

- Increased beam size: 3 → 5
- Stronger repetition penalty: 1.2 → 1.5
- Added `no_repeat_ngram_size=3`
- Added `min_length=20` to encourage longer outputs
- Added `length_penalty=1.0`

**Test this now:**

```bash
python evaluate_model.py --save_predictions
```

---

### **SOLUTION 3: Verify Cross-Attention is Working**

The model might be ignoring image features entirely.

#### Diagnostic Test:

Run the diagnostic script I created:

```bash
python diagnose_decoder.py
```

This will:

- Compare outputs WITH vs WITHOUT image features
- If they're identical → cross-attention is broken
- Check decoder configuration
- Test different prompts

---

### **SOLUTION 4: Fine-tune on Smaller Dataset**

If the model learned generic patterns, fine-tune it on a curated subset of high-quality examples.

#### Steps:

1. Create a subset of 100-200 best training examples
2. Fine-tune for 5-10 epochs with lower learning rate (1e-5)
3. Use this as your final model

---

### **SOLUTION 5: Check Training Data Quality**

Verify that training data actually contains detailed reports:

```bash
# Check a few training examples
Get-Content "data\organized\train\train_metadata.csv" | Select-Object -First 10
```

If training data also has generic reports, you need better data.

---

## 🎯 Recommended Next Steps

### **Immediate (Do Now):**

1. **Re-run evaluation with new parameters:**

   ```bash
   python evaluate_model.py --save_predictions
   ```

2. **Check the new predictions:**

   ```bash
   Get-Content "evaluation_results\predictions.csv" | Select-Object -First 20
   ```

3. **Compare to old results** - if still bad, proceed to retraining

### **Short-term (This Week):**

4. **Retrain the decoder** with more epochs:

   - Modify `train_decoder.py` to train for 30-50 epochs
   - Add validation BLEU score monitoring
   - Save checkpoint with best BLEU, not just best loss

5. **Implement curriculum learning:**
   - Start with simple examples
   - Gradually increase complexity

### **Medium-term (If Above Fails):**

6. **Try different architecture:**

   - Use a larger GPT-2 model (medium or large)
   - Add more cross-attention layers
   - Try a different decoder (BART, T5)

7. **Improve training strategy:**
   - Add reinforcement learning with BLEU as reward
   - Use teacher forcing with scheduled sampling
   - Add auxiliary losses (e.g., medical term prediction)

---

## 📈 Success Metrics

You should aim for:

- **BLEU-4**: > 0.15 (currently 0.02)
- **ROUGE-L**: > 0.35 (currently 0.21)
- **Medical Term Recall**: > 0.50 (currently 0.17)
- **CIDEr**: > 1.5 (currently 0.72)

---

## 🔍 Debugging Checklist

- [ ] Check training loss converged properly
- [ ] Verify cross-attention is active
- [ ] Test with different generation parameters
- [ ] Inspect actual generated outputs
- [ ] Compare training vs test data distribution
- [ ] Check if prompt format matches training
- [ ] Verify image encoder is producing meaningful features

---

## 💡 Quick Wins to Try

1. **Sampling instead of beam search:**

   ```python
   outputs = decoder.gpt2.generate(
       input_ids=input_ids,
       encoder_hidden_states=image_features,
       max_length=256,
       do_sample=True,
       temperature=0.7,
       top_p=0.9,
       repetition_penalty=1.5,
       no_repeat_ngram_size=3
   )
   ```

2. **Ensemble multiple checkpoints:**

   - Average predictions from last 3-5 checkpoints
   - Often improves stability

3. **Post-processing:**
   - Filter out generic phrases
   - Force inclusion of predicted tags in output

---

## 📝 Notes

- The low BLEU but decent perplexity suggests the model learned _something_ but not the right thing
- This is common when training on medical data - models tend to learn safe, generic outputs
- You may need domain-specific training strategies (e.g., forcing medical term generation)

---

**Last Updated:** 2025-11-27 21:48
