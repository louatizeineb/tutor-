# Quick Evaluation Summary

## Run Evaluation

```bash
# Install dependencies (first time only)
pip install nltk rouge-score pycocoevalcap

# Run evaluation
python evaluate_model.py --save_predictions
```

## What Gets Computed

✅ **BLEU-1, 2, 3, 4** - N-gram precision metrics  
✅ **ROUGE-1, 2, L** - Recall-oriented metrics  
✅ **METEOR** - Semantic similarity with synonyms  
✅ **CIDEr** - Consensus metric  
✅ **Perplexity** - Model confidence  
✅ **Medical Term Precision/Recall/F1** - Clinical terminology accuracy  

## Output

- `evaluation_results/metrics.json` - All metrics
- `evaluation_results/predictions.csv` - Generated vs reference reports

## Example Output

```
BLEU-1                        : 0.4523
BLEU-2                        : 0.3214
BLEU-3                        : 0.2456
BLEU-4                        : 0.1892
METEOR                        : 0.3567
ROUGE-1                       : 0.5234
ROUGE-2                       : 0.3456
ROUGE-L                       : 0.4789
CIDEr                         : 1.2345
Perplexity                    : 15.6700
Medical_Term_Precision        : 0.7234
Medical_Term_Recall           : 0.6789
Medical_Term_F1               : 0.7003
```

See `EVALUATION.md` for detailed documentation.
