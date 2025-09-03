# Learning Guide: Medical Text Classification with LoRA and MoE

A comprehensive guide for understanding and learning this medical text classification project.

## 📚 Table of Contents
1. [Prerequisites](#prerequisites)
2. [Core Concepts](#core-concepts)
3. [Understanding the Code](#understanding-the-code)
4. [Step-by-Step Learning Path](#step-by-step-learning-path)
5. [Hands-On Exercises](#hands-on-exercises)
6. [Common Issues & Solutions](#common-issues--solutions)
7. [Further Reading](#further-reading)

## 🎯 Prerequisites

### Required Knowledge
- **Python Programming**: Variables, functions, classes, imports
- **Basic Machine Learning**: Training, validation, evaluation metrics
- **Neural Networks**: Basic understanding of layers, forward/backward pass
- **NLP Basics**: Tokenization, embeddings, text preprocessing

### Recommended Background
- **PyTorch**: Tensor operations, nn.Module, training loops
- **Transformers**: BERT architecture, attention mechanisms
- **Medical Terminology**: Basic understanding helps but not required

## 🧠 Core Concepts

### 1. LoRA (Low-Rank Adaptation)
**What it is**: A technique to efficiently fine-tune large pre-trained models by adding small trainable matrices.

```python
# Instead of fine-tuning all parameters:
# W_original (large matrix) → W_original + ΔW (all trainable)

# LoRA does:
# W_original (frozen) + A × B (small trainable matrices)
# where A is (d × r) and B is (r × d), r << d
```

**Why it's useful**:
- Reduces trainable parameters by 90%+
- Faster training and less memory usage
- Easy to share and deploy

### 2. MoE (Mixture of Experts)
**What it is**: Multiple "expert" networks that specialize in different aspects of the data.

```python
# Traditional: One big network handles everything
input → single_network → output

# MoE: Multiple specialized networks
input → gate_network → selects experts → combine outputs
       ↓
   expert_1, expert_2, ..., expert_8
```

**Key components**:
- **Experts**: Specialized neural networks (8 in our case)
- **Gate**: Decides which experts to use for each input
- **Router**: Combines expert outputs

### 3. LBC (Load Balancing Constraint)
**Problem**: Some experts might become dominant, others unused
**Solution**: Add penalty when experts are unbalanced

```python
# Ensure all experts get roughly equal usage
lbc_loss = balance_penalty * variance_in_expert_usage
```

## 🔍 Understanding the Code

### File Structure Deep Dive

#### `src/run_lora.py` - Standard LoRA
**Purpose**: Baseline LoRA fine-tuning without MoE

**Key sections**:
```python
# 1. Data loading and preprocessing
train_dataset = Dataset.from_pandas(train_df)

# 2. LoRA configuration
lora_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=16,  # rank - lower = fewer parameters
    lora_alpha=32,  # scaling factor
    lora_dropout=0.1
)

# 3. Model setup with LoRA
model = get_peft_model(base_model, lora_config)
```

#### `src/run_loramoe_lbc.py` - Advanced Architecture
**Purpose**: Main implementation combining LoRA + MoE + LBC

**Key classes**:

1. **MoELayer**: The core MoE implementation
```python
class MoELayer(nn.Module):
    def __init__(self, input_dim, output_dim, num_experts=8):
        # Create 8 expert networks
        self.experts = nn.ModuleList([...])
        # Gate decides expert weights
        self.gate = nn.Linear(input_dim, num_experts)
```

2. **BertWithMoE**: BERT + MoE integration
```python
class BertWithMoE(BertForSequenceClassification):
    # Adds MoE layer after BERT encoder
    # Combines BERT features with expert specialization
```

3. **ExpertAnalysisCallback**: Training monitoring
```python
# Tracks expert usage during training
# Saves visualizations and statistics
```

#### `src/eval_loramoe_lbc.py` - Evaluation
**Purpose**: Comprehensive model evaluation and visualization

## 🛤️ Step-by-Step Learning Path

### Phase 1: Setup and Basic Understanding (Week 1)
1. **Environment Setup**
   ```bash
   # Install requirements
   pip install -r requirements.txt
   
   # Verify installation
   python -c "import torch, transformers, peft; print('Success!')"
   ```

2. **Data Exploration**
   ```python
   # Examine the data structure
   import pandas as pd
   
   # Load and inspect training data
   train_df = pd.read_csv('data/medical_tc_train.csv')
   print(train_df.head())
   print(train_df['label'].value_counts())
   
   # Check label mappings
   labels_df = pd.read_csv('data/medical_tc_labels.csv')
   print(labels_df)
   ```

3. **Run Baseline LoRA**
   ```bash
   # Start with simple LoRA training
   python src/run_lora.py \
       --output_dir experiments/learning_lora \
       --num_train_epochs 1 \
       --per_device_train_batch_size 8
   ```

### Phase 2: Understanding MoE (Week 2)
1. **Study MoE Implementation**
   - Read `MoELayer` class line by line
   - Understand expert creation and gating
   - Trace through the forward pass

2. **Visualize Expert Behavior**
   ```python
   # After training, check expert usage
   import json
   with open('experiments/output/visualizations/training_history.json') as f:
       history = json.load(f)
   
   # Plot expert usage over time
   import matplotlib.pyplot as plt
   expert_usage = history['expert_usage_by_epoch']
   plt.plot(expert_usage)
   plt.xlabel('Epoch')
   plt.ylabel('Expert Usage')
   plt.show()
   ```

### Phase 3: Advanced Training (Week 3)
1. **Run Full MoE Training**
   ```bash
   python src/run_loramoe_lbc.py \
       --output_dir experiments/learning_moe \
       --num_train_epochs 5 \
       --per_device_train_batch_size 16
   ```

2. **Analyze Results**
   ```bash
   python src/eval_loramoe_lbc.py \
       --model_path experiments/learning_moe \
       --output_dir experiments/learning_eval
   ```

3. **Compare Architectures**
   - LoRA vs LoRA+MoE performance
   - Parameter counts
   - Training time differences

## 🎯 Hands-On Exercises

### Exercise 1: Modify Expert Count
**Goal**: Understand how expert count affects performance

```python
# In run_loramoe_lbc.py, find:
moe_layer = MoELayer(config.hidden_size, config.hidden_size, num_experts=8)

# Try: num_experts=4, then num_experts=16
# Compare training time and performance
```

### Exercise 2: Experiment with LoRA Parameters
**Goal**: Learn LoRA hyperparameter effects

```python
# Modify LoRA config:
lora_config = LoraConfig(
    r=8,        # Try: 4, 8, 16, 32
    lora_alpha=16,  # Try: 8, 16, 32, 64
    lora_dropout=0.05  # Try: 0.0, 0.1, 0.2
)
```

### Exercise 3: Add New Visualization
**Goal**: Create custom analysis plots

```python
# Add to ExpertAnalysisCallback:
def plot_gate_entropy(self):
    """Plot how 'confused' the gate is over training"""
    entropy_values = self.moe_layer.gate_entropy_history
    plt.plot(entropy_values)
    plt.title('Gate Decision Entropy Over Training')
    plt.xlabel('Training Step')
    plt.ylabel('Entropy')
    plt.savefig(f'{self.output_dir}/gate_entropy.png')
```

### Exercise 4: Medical Domain Analysis
**Goal**: Understand which experts specialize in which conditions

```python
# After training, analyze expert-condition relationships
def analyze_expert_specialization(model, test_data):
    expert_predictions = {}  # expert_id -> [condition_counts]
    
    for batch in test_data:
        # Get expert usage for each sample
        outputs = model(batch, output_expert_weights=True)
        expert_weights = outputs.expert_weights
        predictions = outputs.predictions
        
        # Track which experts are used for which conditions
        for expert_id in range(8):
            if expert_id not in expert_predictions:
                expert_predictions[expert_id] = [0] * 5  # 5 conditions
            
            # Count expert usage per condition
            # ... implementation details ...
    
    return expert_predictions
```

## 🚨 Common Issues & Solutions

### Issue 1: CUDA Out of Memory
**Problem**: GPU runs out of memory during training
**Solutions**:
```bash
# Reduce batch size
--per_device_train_batch_size 8  # instead of 16

# Enable gradient accumulation
--gradient_accumulation_steps 4

# Use gradient checkpointing
--gradient_checkpointing true
```

### Issue 2: Experts Not Learning
**Problem**: Some experts never get used
**Solutions**:
```python
# Increase LBC weight
self.lbc_weight = 0.1  # try 0.01, 0.05, 0.1, 0.2

# Add noise to gate
gate_logits = self.gate(x) + torch.randn_like(gate_logits) * 0.01
```

### Issue 3: Poor Convergence
**Problem**: Training loss not decreasing
**Solutions**:
```python
# Check learning rates
--learning_rate 2e-5  # try 1e-5, 5e-5, 1e-4

# Adjust warmup
--warmup_steps 500  # try 100, 1000

# Check data preprocessing
# Ensure labels are 0-indexed (0,1,2,3,4 not 1,2,3,4,5)
```

## 📖 Further Reading

### Research Papers
1. **LoRA**: ["LoRA: Low-Rank Adaptation of Large Language Models"](https://arxiv.org/abs/2106.09685)
2. **MoE**: ["Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer"](https://arxiv.org/abs/1701.06538)
3. **Switch Transformer**: ["Switch Transformer: Scaling to Trillion Parameter Models"](https://arxiv.org/abs/2101.03961)

### Technical Blogs
- [Hugging Face PEFT Documentation](https://huggingface.co/docs/peft)
- [Understanding Mixture of Experts](https://huggingface.co/blog/moe)
- [Medical NLP with Transformers](https://huggingface.co/blog/biomedical-lm)

### Code References
- [PEFT Examples](https://github.com/huggingface/peft/tree/main/examples)
- [Transformers Medical Examples](https://github.com/huggingface/transformers/tree/main/examples/pytorch/text-classification)

## 🎓 Assessment Checkpoints

### Beginner Level ✅
- [ ] Can run basic LoRA training
- [ ] Understands what LoRA parameters do
- [ ] Can interpret training logs

### Intermediate Level ✅
- [ ] Understands MoE architecture
- [ ] Can modify expert count and analyze results
- [ ] Can create basic visualizations

### Advanced Level ✅
- [ ] Can implement custom expert architectures
- [ ] Understands load balancing mathematics
- [ ] Can optimize for specific medical domains
- [ ] Can extend to other NLP tasks

## 💡 Tips for Success

1. **Start Small**: Begin with 1 epoch, small batch sizes
2. **Monitor Everything**: Check expert usage, gate entropy, LBC loss
3. **Experiment Systematically**: Change one thing at a time
4. **Visualize Results**: Plots reveal insights text logs miss
5. **Read Error Messages**: PyTorch errors are usually informative
6. **Use Debugging Tools**: `pdb`, `print()`, and logging are your friends

Happy Learning! 🚀