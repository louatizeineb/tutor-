# Model Evaluation Guide

This guide explains how to evaluate the trained medical report generation model.

## Installation

First, install the required evaluation dependencies:

```bash
pip install nltk rouge-score pycocoevalcap
```

## Running Evaluation

### Basic Usage

Evaluate the model on the test set:

```bash
python evaluate_model.py --save_predictions
```

### Advanced Options

```bash
python evaluate_model.py \
    --data_dir ./data/organized \
    --decoder_checkpoint ./decoder_checkpoints/best_decoder.pt \
    --batch_size 8 \
    --save_predictions
```

### Arguments

- `--data_dir`: Path to organized dataset (default: `./data/organized`)
- `--decoder_checkpoint`: Path to trained decoder checkpoint (default: `./decoder_checkpoints/best_decoder.pt`)
- `--batch_size`: Batch size for evaluation (default: 8)
- `--save_predictions`: Save predictions to CSV file

## Metrics Computed

### Natural Language Generation Metrics

1. **BLEU (1-4)**: Measures n-gram overlap between generated and reference reports
   - BLEU-1: Unigram precision
   - BLEU-2: Bigram precision
   - BLEU-3: Trigram precision
   - BLEU-4: 4-gram precision

2. **ROUGE (1, 2, L)**: Recall-oriented metrics
   - ROUGE-1: Unigram recall
   - ROUGE-2: Bigram recall
   - ROUGE-L: Longest common subsequence

3. **METEOR**: Harmonic mean of precision and recall with synonym matching

4. **CIDEr**: Consensus-based metric using TF-IDF weighting

5. **Perplexity**: Measures how well the model predicts the reference text

### Medical-Specific Metrics

1. **Medical Term Precision**: Precision of medical terminology usage
2. **Medical Term Recall**: Recall of medical terminology
3. **Medical Term F1**: F1-score for medical terminology

## Output Files

The evaluation script generates two output files in `./evaluation_results/`:

1. **metrics.json**: All computed metrics in JSON format
2. **predictions.csv**: Generated reports alongside reference reports (if `--save_predictions` is used)

### Example metrics.json

```json
{
  "BLEU-1": 0.4523,
  "BLEU-2": 0.3214,
  "BLEU-3": 0.2456,
  "BLEU-4": 0.1892,
  "METEOR": 0.3567,
  "ROUGE-1": 0.5234,
  "ROUGE-2": 0.3456,
  "ROUGE-L": 0.4789,
  "CIDEr": 1.2345,
  "Perplexity": 15.67,
  "Medical_Term_Precision": 0.7234,
  "Medical_Term_Recall": 0.6789,
  "Medical_Term_F1": 0.7003
}
```

### Example predictions.csv

| sample_id | prediction | reference |
|-----------|------------|-----------|
| 0 | Findings: The lungs are clear... | Findings: Clear lungs... |
| 1 | Findings: Cardiomegaly is present... | Findings: Enlarged heart... |

## Interpreting Results

### Good Performance Indicators

- **BLEU-4 > 0.20**: Strong n-gram overlap
- **ROUGE-L > 0.45**: Good structural similarity
- **METEOR > 0.35**: Good semantic matching
- **CIDEr > 1.0**: Strong consensus with references
- **Perplexity < 20**: Model is confident in predictions
- **Medical F1 > 0.65**: Accurate medical terminology usage

### What to Look For

1. **High BLEU scores**: Indicates exact phrase matching
2. **High ROUGE scores**: Indicates good content coverage
3. **High METEOR**: Indicates semantic similarity
4. **Low Perplexity**: Indicates model confidence
5. **High Medical F1**: Indicates accurate clinical terminology

## Troubleshooting

### Missing Dependencies

If you get import errors, install missing packages:

```bash
pip install nltk
pip install rouge-score
pip install pycocoevalcap
```

### NLTK Data Download

The script automatically downloads required NLTK data (wordnet). If this fails, manually download:

```python
import nltk
nltk.download('wordnet')
nltk.download('omw-1.4')
```

### Memory Issues

If you run out of memory:
- Reduce `--batch_size` (try 4 or 2)
- Evaluate on a subset of the test data

## Example Workflow

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run evaluation
python evaluate_model.py --save_predictions

# 3. View results
cat evaluation_results/metrics.json

# 4. Analyze predictions
# Open evaluation_results/predictions.csv in Excel or pandas
```

## Notes

- The evaluation uses greedy decoding (argmax) for report generation
- For better results, consider implementing beam search
- Medical term metrics use a predefined list of common radiology terms
- All metrics are computed at the corpus level for statistical significance
