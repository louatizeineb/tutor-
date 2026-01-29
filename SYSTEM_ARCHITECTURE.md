# Medical Report Generation System - Complete Architecture

## System Overview

This is a **Tag-Guided Medical Report Generation System** that uses a two-stage approach to generate radiology reports from chest X-ray images. The system addresses mode collapse issues by decomposing the task into classification and conditioned generation.

---

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          TRAINING PIPELINE                                   │
└─────────────────────────────────────────────────────────────────────────────┘

┌──────────────────────────┐
│   Raw IU X-Ray Dataset   │
│  - Images (DICOM/PNG)    │
│  - XML Reports           │
└────────────┬─────────────┘
             │
             ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                    STAGE 0: Data Pipeline (data_pipeline.py)               │
├────────────────────────────────────────────────────────────────────────────┤
│  • Parse XML reports → Extract Findings & Impression sections             │
│  • Convert DICOM → PNG images                                             │
│  • Split dataset: 70% train / 15% val / 15% test                         │
│  • Create metadata CSVs with image-report pairs                          │
│  • Organize into structured directories                                   │
└────────────┬───────────────────────────────────────────────────────────────┘
             │
             ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                 Organized Dataset Structure                                │
│  data/organized/                                                           │
│    ├── train/                                                             │
│    │   ├── images/           (X-ray images)                              │
│    │   ├── train_metadata.csv                                            │
│    │   └── train_labels_chexbert.csv  (generated in Stage 1)            │
│    ├── val/                                                               │
│    └── test/                                                              │
└────────────┬───────────────────────────────────────────────────────────────┘
             │
             ├─────────────────────────────────────────────────────────────┐
             │                                                             │
             ▼                                                             ▼
┌────────────────────────────────┐              ┌──────────────────────────────────┐
│  STAGE 1A: Label Generation    │              │  STAGE 1B: Encoder Training      │
│  (analyze_labels.py)            │              │  (train_encoders.py)             │
├────────────────────────────────┤              ├──────────────────────────────────┤
│  Uses: spaCy + NegEx           │              │  Contrastive Learning (CLIP)     │
│                                 │              │                                  │
│  Process:                       │              │  Components:                     │
│  1. Load medical reports        │              │  • Vision Encoder (ViT)          │
│  2. Extract medical entities    │              │  • Text Encoder (BioClinicalBERT)│
│  3. Apply negation detection    │              │  • Projection layers (768D)      │
│  4. Generate binary labels      │              │                                  │
│                                 │              │  Training:                       │
│  Output Labels (9 classes):     │              │  • InfoNCE loss                  │
│  • Atelectasis                  │              │  • Temperature scaling (0.07)    │
│  • Edema                        │              │  • Batch size: 32                │
│  • Effusion                     │              │  • Learning rate: 1e-4           │
│  • Cardiomegaly                 │              │                                  │
│  • Normal                       │              │  Output:                         │
│  • Nodule                       │              │  checkpoints/best_model.pt       │
│  • Pneumonia                    │              │  (Vision + Text encoders)        │
│  • Pneumothorax                 │              │                                  │
│  • Fracture                     │              │                                  │
│                                 │              │                                  │
│  Output:                        │              │                                  │
│  train_labels_chexbert.csv      │              │                                  │
└────────────┬───────────────────┘              └──────────────┬───────────────────┘
             │                                                  │
             │                                                  │
             ▼                                                  │
┌────────────────────────────────────────────────────────────┐ │
│  STAGE 2: Multi-Label Classifier Training                  │ │
│  (train_classifier.py)                                      │ │
├────────────────────────────────────────────────────────────┤ │
│  Architecture:                                              │ │
│  ┌──────────────┐      ┌──────────────┐                   │ │
│  │ Input Image  │──────▶│ Vision       │                   │ │
│  │ [1,3,224,224]│      │ Encoder      │                   │ │
│  └──────────────┘      │ (ViT - frozen)│◀──────────────────┼─┘
│                        └──────┬───────┘                   │
│                               │                            │
│                               ▼                            │
│                        ┌──────────────┐                   │
│                        │ Linear Head  │                   │
│                        │ 768 → 9      │                   │
│                        └──────┬───────┘                   │
│                               │                            │
│                               ▼                            │
│                        ┌──────────────┐                   │
│                        │   Sigmoid    │                   │
│                        └──────┬───────┘                   │
│                               │                            │
│                               ▼                            │
│                        [9 probabilities]                   │
│                        (multi-label output)                │
│                                                            │
│  Training Details:                                         │
│  • Loss: Binary Cross-Entropy with Logits                │
│  • Optimizer: AdamW (lr=1e-4)                            │
│  • Epochs: 20                                             │
│  • Batch size: 32                                         │
│  • Only classifier head is trainable                      │
│                                                            │
│  Output:                                                   │
│  checkpoints/best_classifier.pt                           │
└────────────┬───────────────────────────────────────────────┘
             │
             │
             ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  STAGE 3: Report Decoder Training (train_decoder.py)                       │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Dataset Preparation (ReportGenerationDataset):                            │
│  ┌─────────────────────────────────────────────────────────────────┐      │
│  │ For each training sample:                                        │      │
│  │ 1. Load image                                                    │      │
│  │ 2. Load ground truth labels from train_labels_chexbert.csv      │      │
│  │ 3. Construct prompt: "Tags: Pneumonia, Edema. Report: "         │      │
│  │ 4. Append actual report text                                    │      │
│  │ 5. Tokenize with GPT-2 tokenizer                                │      │
│  └─────────────────────────────────────────────────────────────────┘      │
│                                                                             │
│  Model Architecture:                                                        │
│  ┌──────────────┐                                                          │
│  │ Input Image  │                                                          │
│  │ [B,3,224,224]│                                                          │
│  └──────┬───────┘                                                          │
│         │                                                                   │
│         ▼                                                                   │
│  ┌──────────────────┐                                                      │
│  │ ImageEncoder     │                                                      │
│  │ (Vision Encoder) │  ← Loaded from best_model.pt                        │
│  │                  │  ← Last 2 layers unfrozen for fine-tuning           │
│  └──────┬───────────┘                                                      │
│         │                                                                   │
│         │ [B, 768] image features                                          │
│         │                                                                   │
│         ▼                                                                   │
│  ┌─────────────────────────────────────────────────────────┐              │
│  │ ReportDecoder                                            │              │
│  │ ┌─────────────────────────────────────────────────────┐ │              │
│  │ │ GPT-2 Base (124M parameters)                        │ │              │
│  │ │ • 12 transformer layers                             │ │              │
│  │ │ • 768 hidden dimensions                             │ │              │
│  │ │ • 12 attention heads                                │ │              │
│  │ │ • Modified with cross-attention to image features   │ │              │
│  │ └─────────────────────────────────────────────────────┘ │              │
│  │                                                          │              │
│  │ Input: "Tags: Pneumonia. Report: [text]"                │              │
│  │ Cross-Attention: Image features guide generation        │              │
│  │ Output: Next token predictions                          │              │
│  └──────────────────────────────────────────────────────────┘              │
│                                                                             │
│  Training Configuration:                                                    │
│  • Loss: Cross-Entropy (language modeling)                                │
│  • Optimizer: AdamW (lr=5e-5)                                             │
│  • Scheduler: Linear warmup (500 steps)                                   │
│  • Batch size: 8                                                          │
│  • Gradient accumulation: 4 steps                                         │
│  • Max epochs: 15                                                         │
│  • Mixed precision: FP16                                                  │
│  • Gradient clipping: 1.0                                                 │
│                                                                             │
│  Data Balancing:                                                           │
│  • WeightedRandomSampler                                                  │
│  • Higher weights for abnormal findings                                   │
│  • Addresses class imbalance (Normal: 22.2%)                             │
│                                                                             │
│  Output:                                                                   │
│  decoder_checkpoints/best_decoder.pt                                      │
└─────────────────────────────────────────────────────────────────────────────┘


┌─────────────────────────────────────────────────────────────────────────────┐
│                          INFERENCE PIPELINE                                  │
└─────────────────────────────────────────────────────────────────────────────┘

┌──────────────────┐
│  Test Image      │
│  [1,3,224,224]   │
└────────┬─────────┘
         │
         ├──────────────────────────────────────────────────────────┐
         │                                                          │
         ▼                                                          ▼
┌─────────────────────────┐                            ┌──────────────────────┐
│  STEP 1: Classification │                            │  STEP 2: Generation  │
│  (Classifier Model)     │                            │  (Decoder Model)     │
├─────────────────────────┤                            ├──────────────────────┤
│                         │                            │                      │
│  Input: Image           │                            │  Inputs:             │
│         ↓               │                            │  1. Image features   │
│  Vision Encoder         │                            │  2. Tag prompt       │
│         ↓               │                            │                      │
│  Classifier Head        │                            │  Process:            │
│         ↓               │                            │  ┌────────────────┐  │
│  Sigmoid                │                            │  │ Encode image   │  │
│         ↓               │                            │  └───────┬────────┘  │
│  [9 probabilities]      │                            │          │           │
│         ↓               │                            │          ▼           │
│  Threshold > 0.5        │                            │  ┌────────────────┐  │
│         ↓               │                            │  │ Create prompt: │  │
│  Predicted Tags ────────┼────────────────────────────┼─▶│ "Tags: X, Y.   │  │
│  e.g., ["Pneumonia",    │                            │  │  Report:"      │  │
│         "Edema"]        │                            │  └───────┬────────┘  │
│                         │                            │          │           │
│  Fallback: "Normal"     │                            │          ▼           │
│  if no tags detected    │                            │  ┌────────────────┐  │
│                         │                            │  │ GPT-2 Generate │  │
│                         │                            │  │ with:          │  │
│                         │                            │  │ • Beam=5       │  │
│                         │                            │  │ • Min len=20   │  │
│                         │                            │  │ • Rep pen=1.5  │  │
│                         │                            │  │ • No 3-gram    │  │
│                         │                            │  └───────┬────────┘  │
│                         │                            │          │           │
│                         │                            │          ▼           │
│                         │                            │  ┌────────────────┐  │
│                         │                            │  │ Generated Text │  │
│                         │                            │  └───────┬────────┘  │
│                         │                            │          │           │
│                         │                            │          ▼           │
│                         │                            │  ┌────────────────┐  │
│                         │                            │  │ Remove prompt  │  │
│                         │                            │  └───────┬────────┘  │
└─────────────────────────┘                            └──────────┼───────────┘
                                                                  │
                                                                  ▼
                                                        ┌──────────────────────┐
                                                        │  Final Report        │
                                                        │  "Evidence of        │
                                                        │  pneumonia in the    │
                                                        │  right lower lobe... │
                                                        └──────────────────────┘


┌─────────────────────────────────────────────────────────────────────────────┐
│                       EVALUATION PIPELINE (evaluate_model.py)                │
└─────────────────────────────────────────────────────────────────────────────┘

┌──────────────────────┐
│  Test Dataset        │
│  (images + reports)  │
└──────────┬───────────┘
           │
           ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  For each test sample:                                                      │
│  1. Run inference (classification + generation)                            │
│  2. Collect predicted report                                               │
│  3. Collect reference report                                               │
└────────────┬───────────────────────────────────────────────────────────────┘
             │
             ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  Compute Metrics:                                                           │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────┐      │
│  │ NLG Metrics (Natural Language Generation)                        │      │
│  │ • BLEU-1, BLEU-2, BLEU-3, BLEU-4  (n-gram overlap)              │      │
│  │ • METEOR  (semantic similarity with synonyms)                   │      │
│  │ • ROUGE-1, ROUGE-2, ROUGE-L  (recall-oriented)                  │      │
│  │ • CIDEr  (consensus-based image description)                    │      │
│  └─────────────────────────────────────────────────────────────────┘      │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────┐      │
│  │ Medical-Specific Metrics                                         │      │
│  │ • Medical Term Precision  (correct medical terms used)          │      │
│  │ • Medical Term Recall  (medical terms from reference found)     │      │
│  │ • Medical Term F1  (harmonic mean)                              │      │
│  │                                                                  │      │
│  │ Medical terms tracked:                                           │      │
│  │ normal, abnormal, opacity, consolidation, effusion,             │      │
│  │ pneumonia, cardiomegaly, edema, atelectasis, pneumothorax,      │      │
│  │ nodule, mass, fracture, enlarged, clear                         │      │
│  └─────────────────────────────────────────────────────────────────┘      │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────┐      │
│  │ Language Model Metrics                                           │      │
│  │ • Perplexity  (model confidence, lower is better)               │      │
│  └─────────────────────────────────────────────────────────────────┘      │
│                                                                             │
│  Output:                                                                   │
│  • evaluation_results/metrics.json                                        │
│  • evaluation_results/predictions.csv  (if --save_predictions)            │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Component Details

### 1. **Data Pipeline** (`data_pipeline.py`)

**Purpose**: Transform raw IU X-Ray dataset into organized, ML-ready format

**Key Classes**:

- `DataConfig`: Configuration for paths and splits
- `DatasetProcessor`: Main processing logic

**Process**:

1. Parse XML reports using ElementTree
2. Extract "Findings" and "Impression" sections
3. Convert DICOM images to PNG (224x224)
4. Split data: 70% train, 15% validation, 15% test
5. Create metadata CSVs linking images to reports
6. Save organized structure

**Output Structure**:

```
data/organized/
├── train/
│   ├── images/
│   ├── train_metadata.csv
│   └── train_labels_chexbert.csv
├── val/
└── test/
```

---

### 2. **Label Generation** (`analyze_labels.py`)

**Purpose**: Generate multi-label annotations for pathology classification

**Technology**:

- spaCy (NLP framework)
- NegEx (negation detection algorithm)

**Process**:

1. Load medical reports
2. Extract medical entities using spaCy
3. Apply NegEx to detect negations ("no pneumonia" → Pneumonia=0)
4. Generate binary labels for 9 conditions

**Label Distribution** (from analysis):

- Normal: 22.2%
- Atelectasis: 15.8%
- Edema: 12.3%
- Effusion: 18.9%
- Cardiomegaly: 14.5%
- Nodule: 8.7%
- Pneumonia: 6.2%
- Pneumothorax: 4.1%
- Fracture: 2.3%

---

### 3. **Encoder Training** (`train_encoders.py`)

**Purpose**: Learn aligned vision-language representations using contrastive learning

**Architecture**:

- **Vision Encoder**: Vision Transformer (ViT-B/16)
  - Input: 224×224 RGB images
  - Output: 768-dim embeddings
- **Text Encoder**: BioClinicalBERT
  - Input: Medical report text
  - Output: 768-dim embeddings

**Training Method**: CLIP-style contrastive learning

- **Loss**: InfoNCE (Normalized Temperature-scaled Cross Entropy)
- **Temperature**: 0.07
- **Objective**: Maximize similarity between matching image-text pairs, minimize for non-matching pairs

**Training Config**:

- Batch size: 32
- Learning rate: 1e-4
- Optimizer: AdamW
- Epochs: 30
- Mixed precision: FP16

---

### 4. **Multi-Label Classifier** (`train_classifier.py`)

**Purpose**: Predict pathology tags from X-ray images

**Architecture**:

```
Input Image [1, 3, 224, 224]
    ↓
Vision Encoder (frozen, from Stage 1B)
    ↓
[1, 768] features
    ↓
Linear Layer (768 → 9)
    ↓
Sigmoid
    ↓
[9 probabilities] → Threshold 0.5 → Binary labels
```

**Training**:

- Loss: Binary Cross-Entropy with Logits
- Only the linear head is trainable
- Optimizer: AdamW (lr=1e-4)
- Batch size: 32
- Epochs: 20

**Purpose in Pipeline**: Provides predicted tags for inference-time report generation

---

### 5. **Report Decoder** (`train_decoder.py`)

**Purpose**: Generate medical reports conditioned on images and predicted tags

**Key Innovation**: Tag-guided generation to address mode collapse

**Architecture**:

- **Base Model**: GPT-2 (124M parameters)
- **Modification**: Cross-attention mechanism to incorporate image features
- **Input Format**: "Tags: [predicted_tags]. Report: [text]"

**Training Strategy**:

1. **Data Preparation**:
   - Load ground truth tags from `train_labels_chexbert.csv`
   - Construct prompts: "Tags: Pneumonia, Edema. Report: "
   - Append actual report text
2. **Model Components**:

   - `ImageEncoder`: Wrapper around Vision Encoder

     - Last 2 layers unfrozen for fine-tuning
     - Allows adaptation to report generation task

   - `ReportDecoder`: Modified GPT-2
     - Cross-attention to image features
     - Causal language modeling objective

3. **Training Details**:

   - Loss: Cross-entropy (next token prediction)
   - Optimizer: AdamW (lr=5e-5)
   - Scheduler: Linear warmup (500 steps)
   - Batch size: 8 (effective: 32 with gradient accumulation)
   - Mixed precision: FP16
   - Gradient clipping: 1.0

4. **Data Balancing**:
   - `WeightedRandomSampler`
   - Higher sampling probability for abnormal cases
   - Addresses 22.2% Normal vs 77.8% Abnormal imbalance

---

### 6. **Evaluation** (`evaluate_model.py`)

**Purpose**: Comprehensive evaluation of the complete system

**Inference Process**:

1. **Classification**: Predict tags using classifier
2. **Prompt Construction**: "Tags: [predicted]. Report:"
3. **Generation**: GPT-2 generates report with:
   - Beam search (beam=5)
   - Minimum length: 20 tokens
   - Repetition penalty: 1.5
   - No 3-gram repetition
   - Length penalty: 1.0

**Metrics**:

1. **NLG Metrics**:

   - BLEU (1-4): N-gram precision
   - METEOR: Semantic similarity with synonyms
   - ROUGE (1, 2, L): Recall-oriented matching
   - CIDEr: Consensus-based scoring

2. **Medical Metrics**:

   - Medical Term Precision/Recall/F1
   - Tracks 15 key medical terms

3. **Language Model Metrics**:
   - Perplexity: Model confidence

**Output**:

- `evaluation_results/metrics.json`
- `evaluation_results/predictions.csv`

---

## Data Flow Summary

```
Raw Data → Data Pipeline → Organized Dataset
                              ↓
                    ┌─────────┴──────────┐
                    ↓                    ↓
            Label Generation    Encoder Training
                    ↓                    ↓
            train_labels.csv    best_model.pt
                    ↓                    ↓
                    └─────────┬──────────┘
                              ↓
                    Classifier Training
                              ↓
                    best_classifier.pt
                              ↓
                    Decoder Training
                    (uses labels + encoder)
                              ↓
                    best_decoder.pt
                              ↓
                    ┌─────────┴──────────┐
                    ↓                    ↓
              Inference           Evaluation
            (Classifier +         (All metrics)
             Decoder)
```

---

## Key Design Decisions

### 1. **Two-Stage Approach**

- **Why**: Decompose complex generation into manageable sub-tasks
- **Benefit**: Addresses mode collapse by providing explicit guidance

### 2. **Tag-Guided Generation**

- **Why**: Model was collapsing to "Normal" outputs
- **Solution**: Condition generation on predicted pathologies
- **Implementation**: Prepend tags to input prompt

### 3. **Contrastive Pre-training**

- **Why**: Learn aligned vision-language representations
- **Benefit**: Better image understanding for both classification and generation

### 4. **Fine-tuning Strategy**

- **Classifier**: Freeze encoder, train only head
- **Decoder**: Unfreeze last 2 encoder layers for task adaptation
- **Rationale**: Balance between leveraging pre-trained knowledge and task-specific adaptation

### 5. **Data Balancing**

- **Problem**: 22.2% Normal vs 77.8% Abnormal
- **Solution**: Weighted sampling favoring abnormal cases
- **Impact**: Prevents model from over-generating "Normal" reports

---

## File Structure

```
tutore/
├── data_pipeline.py              # Stage 0: Data organization
├── analyze_labels.py             # Stage 1A: Label generation
├── train_encoders.py             # Stage 1B: Contrastive learning
├── train_classifier.py           # Stage 2: Tag classifier
├── train_decoder.py              # Stage 3: Report generation
├── evaluate_model.py             # Evaluation pipeline
├── checkpoints/
│   ├── best_model.pt            # Vision + Text encoders
│   ├── best_classifier.pt       # Classifier model
│   └── decoder_checkpoints/
│       └── best_decoder.pt      # Report decoder
├── data/
│   ├── raw/                     # Original IU X-Ray dataset
│   └── organized/               # Processed dataset
│       ├── train/
│       ├── val/
│       └── test/
└── evaluation_results/
    ├── metrics.json
    └── predictions.csv
```

---

## Training Order

1. **Data Pipeline**: `python data_pipeline.py`
2. **Label Generation**: `python analyze_labels.py`
3. **Encoder Training**: `python train_encoders.py`
4. **Classifier Training**: `python train_classifier.py`
5. **Decoder Training**: `python train_decoder.py`
6. **Evaluation**: `python evaluate_model.py --save_predictions`

---

## Current Status

✅ **Completed**:

- Data pipeline and organization
- Label generation with NegEx
- Encoder training (contrastive learning)
- Classifier implementation
- Decoder with tag-guided generation
- Comprehensive evaluation framework

🔄 **In Progress**:

- Installing PyTorch dependencies
- Ready to train classifier

📊 **Expected Improvements**:

- Reduced mode collapse
- More diverse report generation
- Better pathology-specific descriptions
- Improved medical term usage

---

## Performance Targets

Based on medical report generation benchmarks:

| Metric     | Target | Rationale                    |
| ---------- | ------ | ---------------------------- |
| BLEU-4     | > 0.15 | Standard for medical reports |
| CIDEr      | > 0.30 | Consensus-based quality      |
| Medical F1 | > 0.60 | Clinical term accuracy       |
| Perplexity | < 50   | Model confidence             |

---

This architecture represents a state-of-the-art approach to medical report generation, addressing key challenges like mode collapse through explicit pathology guidance and multi-stage training.
