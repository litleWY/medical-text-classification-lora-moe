# Medical Text Classification with LoRA and MoE

A research project implementing medical text classification using Low-Rank Adaptation (LoRA) and Mixture of Experts (MoE) architectures with Load Balancing Constraint (LBC).

## Overview

This project explores advanced neural network architectures for medical text classification, combining:
- **LoRA (Low-Rank Adaptation)**: Efficient fine-tuning of pre-trained language models
- **MoE (Mixture of Experts)**: Scalable neural architecture with expert specialization
- **LBC (Load Balancing Constraint)**: Ensures balanced expert utilization

## Project Structure

```
├── src/                    # Source code
│   ├── run_lora.py        # Standard LoRA fine-tuning
│   ├── run_loramoe_lbc.py # LoRA + MoE with LBC implementation
│   └── eval_loramoe_lbc.py # Model evaluation script
├── data/                   # Medical datasets
│   ├── medical_tc_train.csv   # Training data
│   ├── medical_tc_test.csv    # Test data
│   └── medical_tc_labels.csv  # Label mappings (5 medical conditions)
├── experiments/            # Training outputs and checkpoints
├── models/                 # Final trained models
├── docs/                   # Research documentation
├── scripts/                # Utility scripts
└── requirements.txt        # Python dependencies
```

## Medical Conditions

The model classifies text into 5 medical categories:
1. **Neoplasms** - Tumor and cancer-related conditions
2. **Digestive System Diseases** - Gastrointestinal disorders
3. **Nervous System Diseases** - Neurological conditions
4. **Cardiovascular Diseases** - Heart and circulatory disorders  
5. **General Pathological Conditions** - Systemic medical conditions

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd medical-text-classification

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Standard LoRA Training
```bash
python src/run_lora.py \
    --model_name_or_path bert-base-uncased \
    --train_file data/medical_tc_train.csv \
    --label_file data/medical_tc_labels.csv \
    --output_dir experiments/lora_output \
    --num_train_epochs 30 \
    --per_device_train_batch_size 16
```

### LoRA + MoE with LBC Training
```bash
python src/run_loramoe_lbc.py \
    --model_name_or_path bert-base-uncased \
    --train_file data/medical_tc_train.csv \
    --label_file data/medical_tc_labels.csv \
    --output_dir experiments/loramoe_output \
    --num_train_epochs 30 \
    --per_device_train_batch_size 80
```

### Model Evaluation
```bash
python src/eval_loramoe_lbc.py \
    --model_path experiments/loramoe_output \
    --test_file data/medical_tc_test.csv \
    --output_dir experiments/evaluation
```

## Features

- **Efficient Fine-tuning**: LoRA reduces trainable parameters while maintaining performance
- **Expert Specialization**: MoE architecture allows different experts to specialize in different medical domains
- **Load Balancing**: LBC ensures all experts are utilized effectively
- **Visualization**: Training curves, expert analysis, and classification reports
- **Comprehensive Evaluation**: Detailed performance metrics and error analysis

## Key Components

### MoE Architecture
- **8 Expert Networks**: Each specializes in different aspects of medical text
- **Gating Network**: Routes input to the most relevant experts
- **Load Balancing**: Prevents expert collapse and ensures balanced utilization

### LoRA Integration
- **Low-rank adaptation** of attention weights
- **Efficient training** with minimal parameter overhead
- **Easy deployment** and model sharing

## Results

The experiments directory contains:
- Training visualizations and learning curves
- Expert utilization analysis
- Classification reports and confusion matrices
- Model checkpoints and configurations

## Requirements

- Python 3.8+
- PyTorch 
- Transformers 4.52+
- PEFT (Parameter-Efficient Fine-Tuning)
- Datasets, NumPy, Pandas
- Matplotlib, Seaborn (for visualizations)

## Research Context

This project is part of medical NLP research exploring efficient architectures for healthcare text classification. The combination of LoRA and MoE provides both parameter efficiency and model capacity, making it suitable for specialized medical domains.

## License

This project is for research and educational purposes.