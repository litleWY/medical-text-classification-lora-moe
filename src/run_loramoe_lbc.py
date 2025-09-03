# ========================== 依赖导入 ==========================
import logging
import os
import sys
from dataclasses import dataclass, field
from typing import Optional
import json
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from datasets import Dataset, load_metric
from transformers import (
    AutoConfig,
    AutoTokenizer,
    DataCollatorWithPadding,
    EvalPrediction,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
    default_data_collator,
    set_seed,
    AutoModelForSequenceClassification,
    BertForSequenceClassification,
    TrainerCallback
)
from transformers.modeling_outputs import SequenceClassifierOutput
from peft import get_peft_model, LoraConfig, TaskType

# ========================== Enhanced MoE 层，含 LBC ==========================
class MoELayer(nn.Module):
    def __init__(self, input_dim, output_dim, num_experts=8):
        super().__init__()
        self.num_experts = num_experts
        self.last_lbc_loss = None
        self.expert_usage_history = []
        self.gate_entropy_history = []
        
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, output_dim),
                nn.ReLU()
            ) for _ in range(num_experts)
        ])
        self.gate = nn.Linear(input_dim, num_experts)

    def forward(self, x):
        # x: [batch, seq_len, hidden]
        gate_scores = F.softmax(self.gate(x), dim=-1)  # [batch, seq_len, experts]
        expert_outs = torch.stack([expert(x) for expert in self.experts], dim=-1)  # [batch, seq_len, hidden, experts]
        gate = gate_scores.unsqueeze(2)  # [batch, seq_len, 1, experts]
        output = (expert_outs * gate).sum(dim=-1)  # [batch, seq_len, hidden]

        # 计算并保存 LBC loss
        expert_load = gate_scores.sum(dim=[0, 1])  # [experts]
        expert_load = expert_load / expert_load.sum()
        ideal = torch.full_like(expert_load, 1.0 / self.num_experts)
        self.last_lbc_loss = F.mse_loss(expert_load, ideal)
        
        # 记录专家使用情况和门控熵
        if self.training:
            self.expert_usage_history.append(expert_load.detach().cpu().numpy())
            # 计算门控熵 (衡量专家选择的多样性)
            gate_entropy = -torch.sum(gate_scores * torch.log(gate_scores + 1e-8), dim=-1).mean()
            self.gate_entropy_history.append(gate_entropy.detach().cpu().item())
        
        return output

    def get_expert_stats(self):
        """获取专家使用统计"""
        if not self.expert_usage_history:
            return None
        
        usage_array = np.array(self.expert_usage_history)
        return {
            'mean_usage': usage_array.mean(axis=0),
            'std_usage': usage_array.std(axis=0),
            'usage_history': usage_array,
            'entropy_history': self.gate_entropy_history
        }

# ========================== Enhanced BERT 模型，加入 LBC MoE ==========================
class BertForSequenceClassificationWithMoE(BertForSequenceClassification):
    def __init__(self, config):
        super().__init__(config)
        hidden_size = config.hidden_size
        intermediate_size = config.intermediate_size
        # 用 MoE 层替换最后 encoder 层的 intermediate.dense
        self.moe_layer = MoELayer(hidden_size, intermediate_size, num_experts=4)
        self.bert.encoder.layer[-1].intermediate.dense = self.moe_layer

    def forward(self,
                input_ids=None,
                attention_mask=None,
                token_type_ids=None,
                inputs_embeds=None,
                labels=None,
                **kwargs):
        # 清理 Trainer 附加参数
        for k in ['output_hidden_states', 'return_dict', 'num_items_in_batch']:
            kwargs.pop(k, None)
        
        # BERT forward
        bert_outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            inputs_embeds=inputs_embeds,
            output_hidden_states=False,
            return_dict=True
        )
        sequence_output = bert_outputs.last_hidden_state  # [batch, seq_len, hidden]

        # MoE及LBC
        moe_output = self.moe_layer(sequence_output)
        lbc_loss = self.moe_layer.last_lbc_loss

        # 后续常规模块
        layer_output = self.bert.encoder.layer[-1].output(moe_output, sequence_output)
        pooled_output = self.bert.pooler(layer_output)
        logits = self.classifier(pooled_output)

        loss = None
        if labels is not None:
            ce_loss = nn.CrossEntropyLoss()(logits, labels)
            loss = ce_loss + 0.01 * lbc_loss
        else:
            ce_loss = None

        # 返回符合 HuggingFace Trainer 要求的 SequenceClassifierOutput
        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=None,
            attentions=None
        )

# ========================== 可视化回调类 ==========================
class VisualizationCallback(TrainerCallback):
    def __init__(self, output_dir):
        self.output_dir = output_dir
        self.train_losses = []
        self.eval_losses = []
        self.eval_accuracies = []
        self.lbc_losses = []
        self.ce_losses = []
        self.steps = []
        self.eval_steps = []
        # 用于记录学习率日志
        self.lr_history = []
        self.lr_steps = []
        
        # 创建可视化目录
        self.viz_dir = os.path.join(output_dir, "visualizations")
        os.makedirs(self.viz_dir, exist_ok=True)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            current_step = state.global_step
            
            # 记录训练损失
            if 'loss' in logs:
                self.train_losses.append(logs['loss'])
                self.steps.append(current_step)
            
            # 记录评估指标
            if 'eval_loss' in logs:
                self.eval_losses.append(logs['eval_loss'])
                self.eval_steps.append(current_step)
            
            if 'eval_accuracy' in logs:
                self.eval_accuracies.append(logs['eval_accuracy'])
            
            # 记录学习率
            if 'learning_rate' in logs:
                self.lr_history.append(logs['learning_rate'])
                self.lr_steps.append(current_step)

    def on_epoch_end(self, args, state, control, **kwargs):
        """每个epoch结束时生成可视化"""
        if kwargs.get('model'):
            model = kwargs['model']
            if hasattr(model, 'moe_layer') or hasattr(model.base_model.model, 'moe_layer'):
                # 获取MoE层 (处理PEFT包装的情况)
                moe_layer = None
                if hasattr(model, 'moe_layer'):
                    moe_layer = model.moe_layer
                elif hasattr(model, 'base_model') and hasattr(model.base_model, 'model'):
                    if hasattr(model.base_model.model, 'moe_layer'):
                        moe_layer = model.base_model.model.moe_layer
                
                if moe_layer:
                    self._plot_expert_usage(moe_layer, int(state.epoch))

    def _plot_expert_usage(self, moe_layer, epoch):
        """绘制专家使用情况"""
        stats = moe_layer.get_expert_stats()
        if stats is None:
            return
            
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'Expert Analysis - Epoch {epoch}', fontsize=16)
        
        # 1. 专家平均使用率
        axes[0, 0].bar(range(moe_layer.num_experts), stats['mean_usage'], 
                       yerr=stats['std_usage'], capsize=5)
        axes[0, 0].axhline(y=1/moe_layer.num_experts, color='r', linestyle='--', 
                          label='Ideal Balance')
        axes[0, 0].set_title('Expert Usage Distribution')
        axes[0, 0].set_xlabel('Expert Index')
        axes[0, 0].set_ylabel('Usage Probability')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. 专家使用历史
        usage_history = stats['usage_history']
        for i in range(moe_layer.num_experts):
            axes[0, 1].plot(usage_history[:, i], label=f'Expert {i}', alpha=0.7)
        axes[0, 1].axhline(y=1/moe_layer.num_experts, color='r', linestyle='--', 
                          alpha=0.5, label='Ideal')
        axes[0, 1].set_title('Expert Usage Over Time')
        axes[0, 1].set_xlabel('Training Step')
        axes[0, 1].set_ylabel('Usage Probability')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. 门控熵历史
        axes[1, 0].plot(stats['entropy_history'], color='green', alpha=0.7)
        axes[1, 0].set_title('Gate Entropy Over Time')
        axes[1, 0].set_xlabel('Training Step')
        axes[1, 0].set_ylabel('Entropy')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. 专家使用热力图
        if len(usage_history) > 10:
            # 取最近的步骤显示热力图
            recent_usage = usage_history[-min(50, len(usage_history)):]
            im = axes[1, 1].imshow(recent_usage.T, aspect='auto', cmap='viridis')
            axes[1, 1].set_title('Recent Expert Usage Heatmap')
            axes[1, 1].set_xlabel('Training Step')
            axes[1, 1].set_ylabel('Expert Index')
            plt.colorbar(im, ax=axes[1, 1])
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.viz_dir, f'expert_analysis_epoch_{epoch}.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()

    def on_train_end(self, args, state, control, **kwargs):
        """训练结束时生成综合可视化"""
        self._plot_training_curves()
        self._save_training_history()

    def _plot_training_curves(self):
        """绘制训练曲线"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Training Progress', fontsize=16)
        
        # 1. 训练损失
        if self.train_losses:
            axes[0, 0].plot(self.steps, self.train_losses, 'b-', alpha=0.7, label='Train Loss')
            axes[0, 0].set_title('Training Loss')
            axes[0, 0].set_xlabel('Steps')
            axes[0, 0].set_ylabel('Loss')
            axes[0, 0].grid(True, alpha=0.3)
            axes[0, 0].legend()
        
        # 2. 评估损失和准确率
        if self.eval_losses:
            ax1 = axes[0, 1]
            ax2 = ax1.twinx()
            
            line1 = ax1.plot(self.eval_steps, self.eval_losses, 'r-', alpha=0.7, label='Eval Loss')
            ax1.set_xlabel('Steps')
            ax1.set_ylabel('Loss', color='r')
            ax1.tick_params(axis='y', labelcolor='r')
            
            if self.eval_accuracies:
                line2 = ax2.plot(self.eval_steps, self.eval_accuracies, 'g-', alpha=0.7, label='Accuracy')
                ax2.set_ylabel('Accuracy', color='g')
                ax2.tick_params(axis='y', labelcolor='g')
            
            axes[0, 1].set_title('Evaluation Metrics')
            axes[0, 1].grid(True, alpha=0.3)
        
        # 3. 训练vs评估损失对比
        if self.train_losses and self.eval_losses:
            # 插值使步骤对齐
            from scipy import interpolate
            if len(self.eval_steps) > 1:
                f_eval = interpolate.interp1d(self.eval_steps, self.eval_losses, 
                                            kind='linear', fill_value='extrapolate')
                aligned_eval_losses = f_eval(self.steps)
                
                axes[1, 0].plot(self.steps, self.train_losses, 'b-', alpha=0.7, label='Train')
                axes[1, 0].plot(self.steps, aligned_eval_losses, 'r-', alpha=0.7, label='Eval')
                axes[1, 0].set_title('Train vs Eval Loss')
                axes[1, 0].set_xlabel('Steps')
                axes[1, 0].set_ylabel('Loss')
                axes[1, 0].legend()
                axes[1, 0].grid(True, alpha=0.3)
        
        # 4. 学习率变化
        if self.lr_history:
            axes[1, 1].plot(self.lr_steps, self.lr_history, 'm-', alpha=0.7, label='Learning Rate')
            axes[1, 1].set_title('Learning Rate Schedule')
            axes[1, 1].set_xlabel('Steps')
            axes[1, 1].set_ylabel('LR')
            axes[1, 1].grid(True, alpha=0.3)
            axes[1, 1].legend()
        else:
            axes[1, 1].text(0.5, 0.5, 'No LR data recorded', 
                            ha='center', va='center', transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('Learning Rate')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.viz_dir, 'training_curves.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()

    def _save_training_history(self):
        """保存训练历史数据"""
        history = {
            'steps': self.steps,
            'train_losses': self.train_losses,
            'eval_steps': self.eval_steps,
            'eval_losses': self.eval_losses,
            'eval_accuracies': self.eval_accuracies,
            'lr_steps': self.lr_steps,
            'lr_history': self.lr_history
        }
        
        with open(os.path.join(self.viz_dir, 'training_history.json'), 'w') as f:
            json.dump(history, f, indent=2)

# ========================== 参数定义 ==========================
@dataclass
class DataTrainingArguments:
    train_file: str = field(default="medical_tc_train.csv")
    label_file: str = field(default="medical_tc_labels.csv")
    max_seq_length: int = field(default=256)
    pad_to_max_length: bool = field(default=True)
    overwrite_cache: bool = field(default=False)
    validation_split_ratio: float = field(default=0.1)

@dataclass
class ModelArguments:
    model_name_or_path: str = field(
        default="bert-base-uncased",
        metadata={"help": "模型名称或路径，如bert-base-uncased"}
    )

# ========================== 主程序入口 ==========================
def main():
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith('.json'):
        model_args, data_args, training_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO
    )
    logger = logging.getLogger(__name__)
    set_seed(training_args.seed)

    # 加载标签
    labels_df = pd.read_csv(data_args.label_file)
    labels_df = labels_df.sort_values('condition_label')
    label_list = labels_df['condition_name'].tolist()
    num_labels = len(label_list)
    logger.info(f"Loaded {num_labels} labels: {label_list}")

    # 读取训练数据
    df = pd.read_csv(data_args.train_file)
    if 'condition_label' not in df.columns:
        raise ValueError("训练数据中缺少 'condition_label' 列")
    df['label'] = df['condition_label'].astype(int) - 1
    df = df.drop(columns=['condition_label'])
    
    logger.info(f"Loaded {len(df)} training samples")
    logger.info(f"Label distribution:\n{df['label'].value_counts().sort_index()}")

    raw_dataset = Dataset.from_pandas(df)
    split = raw_dataset.train_test_split(test_size=data_args.validation_split_ratio, seed=training_args.seed)
    train_dataset, eval_dataset = split['train'], split['test']

    # 加载模型及 tokenizer
    config = AutoConfig.from_pretrained(model_args.model_name_or_path, num_labels=num_labels)
    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, use_fast=True)

    # 初始化模型并加载预训练权重
    model = BertForSequenceClassificationWithMoE(config)
    pretrained = AutoModelForSequenceClassification.from_pretrained(
        model_args.model_name_or_path, config=config
    )
    model.bert.load_state_dict(pretrained.bert.state_dict(), strict=False)
    logger.info("Loaded pretrained BERT weights")

    # 应用 LoRA 轻量微调
    lora_config = LoraConfig(
        r=8,
        lora_alpha=32,
        target_modules=['query', 'value'],
        lora_dropout=0.1,
        bias='none',
        task_type=TaskType.SEQ_CLS
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 数据预处理函数
    def preprocess_fn(examples):
        tokens = tokenizer(
            examples['medical_abstract'],
            padding='max_length' if data_args.pad_to_max_length else False,
            truncation=True,
            max_length=data_args.max_seq_length
        )
        tokens['labels'] = examples['label']
        return tokens

    train_dataset = train_dataset.map(preprocess_fn, batched=True)
    eval_dataset = eval_dataset.map(preprocess_fn, batched=True)

    # 评价指标
    metric = load_metric('accuracy')
    def compute_metrics(p: EvalPrediction):
        # p.predictions 已经是 logits 数组
        preds = np.argmax(p.predictions, axis=1)
        return metric.compute(predictions=preds, references=p.label_ids)

    data_collator = default_data_collator if data_args.pad_to_max_length else DataCollatorWithPadding(tokenizer)

    # 创建可视化回调
    viz_callback = VisualizationCallback(training_args.output_dir)

    # Trainer 设置
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[viz_callback]
    )

    # 训练与评估
    if training_args.do_train:
        logger.info("*** Starting Training ***")
        trainer.train()
        trainer.save_model()
        
        # 保存最终的训练指标
        final_train_result = trainer.evaluate(train_dataset)
        trainer.save_metrics('train', final_train_result)
        logger.info(f"Final training results: {final_train_result}")

    if training_args.do_eval:
        logger.info("*** Starting Evaluation ***")
        eval_result = trainer.evaluate()
        trainer.save_metrics('eval', eval_result)
        logger.info(f"Final evaluation results: {eval_result}")

    logger.info(f"Visualizations saved to: {viz_callback.viz_dir}")

if __name__ == '__main__':
    main()
