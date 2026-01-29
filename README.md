# Medical Report Generation

This project implements a deep learning model for generating medical reports from chest X-ray images. It uses a combination of Vision Transformer (ViT) for image encoding, ClinicalBERT for text encoding, and GPT-2 for report generation.

## Key Features

*   **Vision Encoder**: Uses a pre-trained Vision Transformer (ViT) to extract features from X-ray images.
*   **Text Encoder**: Uses ClinicalBERT to encode medical reports.
*   **Contrastive Learning**: Aligns image and text representations using contrastive loss (InfoNCE).
*   **Decoder**: Uses a GPT-2 based decoder with cross-attention to generate medical reports from image features.
*   **Comprehensive Evaluation**: Includes metrics like BLEU, ROUGE, METEOR, CIDEr, and medical-specific metrics.

## Installation

1.  **Clone the repository** (if applicable).
2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
    *Note: You may need to install `torch` separately depending on your CUDA version.*

## Usage

### 1. Data Preparation

The data pipeline handles downloading (if configured), processing, and splitting the dataset.

```bash
python data_pipeline.py
```

This will organize the data into `data/organized` with train/val/test splits.

### 2. Train Encoders (Stage 1)

Train the vision and text encoders using contrastive learning to align the image and text embeddings.

```bash
python train_encoders.py
```

*   **Output**: Checkpoints saved in `checkpoints/`.
*   **Logging**: Training logs in `training.log`.

### 3. Train Decoder (Stage 2)

Train the GPT-2 decoder to generate reports using the pre-trained vision encoder.

```bash
python train_decoder.py
```

*   **Output**: Checkpoints saved in `decoder_checkpoints/`.
*   **Logging**: Training logs in `decoder_training.log`.

### 4. Evaluation

Evaluate the trained model on the test set.

```bash
python evaluate_model.py --save_predictions
```

For detailed evaluation instructions and metrics explanation, please refer to [EVALUATION.md](EVALUATION.md).

## File Structure

*   `data_pipeline.py`: Data loading, processing, and splitting logic.
*   `train_encoders.py`: Script for training the vision and text encoders (Contrastive Learning).
*   `train_decoder.py`: Script for training the report generation decoder.
*   `evaluate_model.py`: Script for evaluating the model performance.
*   `generate_reports.py`: Utility to generate reports for specific images.
*   `requirements.txt`: List of Python dependencies.
*   `EVALUATION.md`: Detailed guide on model evaluation.

## Requirements

*   Python 3.8+
*   PyTorch
*   Transformers (Hugging Face)
*   TorchXRayVision
*   NLTK, ROUGE-score, pycocoevalcap (for evaluation)
