import logging
import os
import sys
from dataclasses import dataclass, field
from typing import Optional
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.manifold import TSNE
import umap

import numpy as np
import pandas as pd
import torch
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
    AutoModelForSequenceClassification,
    BertForSequenceClassification,
)
from transformers.modeling_outputs import SequenceClassifierOutput
from peft import PeftModel

# --------- LoRA + MoE 相关代码（与训练脚本中保持一致） ---------
import torch.nn as nn
import torch.nn.functional as F

class MoELayer(nn.Module):
    def __init__(self, input_dim, output_dim, num_experts=8):
        super().__init__()
        self.num_experts = num_experts
        self.last_lbc_loss = None
        self.expert_usage_history = []
        self.gate_scores_all = []  # 用于分析门控分布
        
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
        
        # 记录门控分数用于后续分析
        if not self.training:  # 评估时记录
            cls_gate_scores = gate_scores[:, 0, :].detach().cpu().numpy()  # [batch, experts]
            self.gate_scores_all.append(cls_gate_scores)
            self.expert_usage_history.append(expert_load.detach().cpu().numpy())
        
        return output

    def get_gate_analysis(self):
        """获取门控分析数据"""
        if not self.gate_scores_all:
            return None
        
        all_gates = np.vstack(self.gate_scores_all)
        usage_array = np.array(self.expert_usage_history)
        
        return {
            'gate_scores': all_gates,  # [num_samples, num_experts]
            'mean_gate_scores': all_gates.mean(axis=0),
            'std_gate_scores': all_gates.std(axis=0),
            'expert_usage': usage_array.mean(axis=0),
            'usage_std': usage_array.std(axis=0)
        }

class BertForSequenceClassificationWithMoE(BertForSequenceClassification):
    def __init__(self, config):
        super().__init__(config)
        hidden_size = config.hidden_size
        intermediate_size = config.intermediate_size
        # 用 MoE 层替换最后一层 encoder 的 intermediate.dense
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

        # BERT 正常前向：关闭 hidden_states（output_hidden_states=False）
        bert_outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            inputs_embeds=inputs_embeds,
            output_hidden_states=False,
            return_dict=True
        )
        sequence_output = bert_outputs.last_hidden_state  # [batch, seq_len, hidden]

        # MoE 以及 LBC
        moe_output = self.moe_layer(sequence_output)
        lbc_loss = self.moe_layer.last_lbc_loss

        # 后续常规模块
        layer_output = self.bert.encoder.layer[-1].output(moe_output, sequence_output)
        pooled_output = self.bert.pooler(layer_output)  # [batch, hidden]
        logits = self.classifier(pooled_output)        # [batch, num_labels]

        loss = None
        if labels is not None:
            ce_loss = nn.CrossEntropyLoss()(logits, labels)
            loss = ce_loss + 0.01 * lbc_loss

        # 返回 SequenceClassifierOutput，其中 hidden_states 用来携带 pooled_output
        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=pooled_output,  # 用 hidden_states 字段来存 pooled_output
            attentions=None
        )

# --------- 评估可视化类 ---------
class EvaluationVisualizer:
    def __init__(self, output_dir, label_names):
        self.output_dir = output_dir
        self.label_names = label_names
        self.viz_dir = os.path.join(output_dir, "eval_visualizations")
        os.makedirs(self.viz_dir, exist_ok=True)
        
        # 设置绘图样式
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")

    def plot_confusion_matrix(self, y_true, y_pred, save_name="confusion_matrix"):
        """绘制混淆矩阵"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.label_names,
                   yticklabels=self.label_names)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(os.path.join(self.viz_dir, f'{save_name}.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()

    def plot_classification_report(self, y_true, y_pred, save_name="classification_report"):
        """绘制分类报告"""
        report = classification_report(y_true, y_pred, 
                                     target_names=self.label_names,
                                     output_dict=True)
        
        # 提取指标
        metrics_df = pd.DataFrame(report).transpose()
        metrics_df = metrics_df.iloc[:-3]  # 排除accuracy, macro avg, weighted avg
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # Precision
        axes[0].bar(range(len(self.label_names)), metrics_df['precision'].iloc[:len(self.label_names)])
        axes[0].set_title('Precision by Class')
        axes[0].set_xlabel('Class')
        axes[0].set_ylabel('Precision')
        axes[0].set_xticks(range(len(self.label_names)))
        axes[0].set_xticklabels(self.label_names, rotation=45, ha='right')
        axes[0].grid(True, alpha=0.3)
        
        # Recall
        axes[1].bar(range(len(self.label_names)), metrics_df['recall'].iloc[:len(self.label_names)])
        axes[1].set_title('Recall by Class')
        axes[1].set_xlabel('Class')
        axes[1].set_ylabel('Recall')
        axes[1].set_xticks(range(len(self.label_names)))
        axes[1].set_xticklabels(self.label_names, rotation=45, ha='right')
        axes[1].grid(True, alpha=0.3)
        
        # F1-Score
        axes[2].bar(range(len(self.label_names)), metrics_df['f1-score'].iloc[:len(self.label_names)])
        axes[2].set_title('F1-Score by Class')
        axes[2].set_xlabel('Class')
        axes[2].set_ylabel('F1-Score')
        axes[2].set_xticks(range(len(self.label_names)))
        axes[2].set_xticklabels(self.label_names, rotation=45, ha='right')
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.viz_dir, f'{save_name}.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # 保存数值报告
        with open(os.path.join(self.viz_dir, f'{save_name}.txt'), 'w') as f:
            f.write(classification_report(y_true, y_pred, target_names=self.label_names))

    def plot_expert_analysis(self, moe_layer, y_true, y_pred, save_name="expert_analysis"):
        """分析和可视化专家使用情况"""
        gate_analysis = moe_layer.get_gate_analysis()
        if gate_analysis is None:
            return
        
        gate_scores = gate_analysis['gate_scores']
        # 只取前 len(y_true) 行，确保与 y_true 匹配
        gate_scores = gate_scores[: len(y_true), :]

        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        fig.suptitle('Expert Analysis During Evaluation', fontsize=16)
        
        # 1. 整体专家使用分布
        axes[0, 0].bar(range(moe_layer.num_experts), gate_analysis['expert_usage'],
                      yerr=gate_analysis['usage_std'], capsize=5)
        axes[0, 0].axhline(y=1/moe_layer.num_experts, color='r', linestyle='--', 
                          label='Ideal Balance')
        axes[0, 0].set_title('Expert Usage Distribution')
        axes[0, 0].set_xlabel('Expert Index')
        axes[0, 0].set_ylabel('Usage Probability')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. 门控分数分布
        axes[0, 1].boxplot([gate_scores[:, i] for i in range(moe_layer.num_experts)],
                          labels=[f'Expert {i}' for i in range(moe_layer.num_experts)])
        axes[0, 1].set_title('Gate Scores Distribution')
        axes[0, 1].set_ylabel('Gate Score')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. 按类别的专家使用情况
        unique_labels = np.unique(y_true)
        expert_by_class = np.zeros((len(unique_labels), moe_layer.num_experts))
        
        for i, label in enumerate(unique_labels):
            mask = (y_true == label)
            if mask.sum() > 0:
                expert_by_class[i] = gate_scores[mask].mean(axis=0)
        
        im = axes[0, 2].imshow(expert_by_class, aspect='auto', cmap='viridis')
        axes[0, 2].set_title('Expert Usage by Class')
        axes[0, 2].set_xlabel('Expert Index')
        axes[0, 2].set_ylabel('Class')
        axes[0, 2].set_yticks(range(len(unique_labels)))
        axes[0, 2].set_yticklabels([self.label_names[i] for i in unique_labels])
        plt.colorbar(im, ax=axes[0, 2])
        
        # 4. 预测正确 vs 错误的专家使用对比
        correct_mask = (y_true == y_pred)
        if correct_mask.sum() > 0 and (~correct_mask).sum() > 0:
            correct_usage = gate_scores[correct_mask].mean(axis=0)
            incorrect_usage = gate_scores[~correct_mask].mean(axis=0)
            
            x = np.arange(moe_layer.num_experts)
            width = 0.35
            
            axes[1, 0].bar(x - width/2, correct_usage, width, label='Correct', alpha=0.8)
            axes[1, 0].bar(x + width/2, incorrect_usage, width, label='Incorrect', alpha=0.8)
            axes[1, 0].set_title('Expert Usage: Correct vs Incorrect Predictions')
            axes[1, 0].set_xlabel('Expert Index')
            axes[1, 0].set_ylabel('Average Gate Score')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        
        # 5. 门控熵分布
        gate_entropy = -np.sum(gate_scores * np.log(gate_scores + 1e-8), axis=1)
        axes[1, 1].hist(gate_entropy, bins=30, alpha=0.7, density=True)
        axes[1, 1].axvline(gate_entropy.mean(), color='r', linestyle='--', 
                          label=f'Mean: {gate_entropy.mean():.3f}')
        axes[1, 1].set_title('Gate Entropy Distribution')
        axes[1, 1].set_xlabel('Entropy')
        axes[1, 1].set_ylabel('Density')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        # 6. 专家协作模式 (相关性矩阵)
        expert_corr = np.corrcoef(gate_scores.T)
        im = axes[1, 2].imshow(expert_corr, cmap='coolwarm', vmin=-1, vmax=1)
        axes[1, 2].set_title('Expert Correlation Matrix')
        axes[1, 2].set_xlabel('Expert Index')
        axes[1, 2].set_ylabel('Expert Index')
        for i in range(moe_layer.num_experts):
            for j in range(moe_layer.num_experts):
                axes[1, 2].text(j, i, f'{expert_corr[i, j]:.2f}',
                               ha='center', va='center', color='white' if abs(expert_corr[i, j]) > 0.5 else 'black')
        plt.colorbar(im, ax=axes[1, 2])
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.viz_dir, f'{save_name}.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()

    def plot_feature_visualization(self, embeddings, y_true, y_pred, save_name="feature_viz"):
        """可视化特征空间"""
        if embeddings.shape[0] > 1000:  # 如果样本太多，随机采样
            indices = np.random.choice(embeddings.shape[0], 1000, replace=False)
            embeddings_sample = embeddings[indices]
            y_true_sample = y_true[indices]
            y_pred_sample = y_pred[indices]
        else:
            embeddings_sample = embeddings
            y_true_sample = y_true
            y_pred_sample = y_pred

        fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        
        # t-SNE 可视化
        try:
            tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(embeddings_sample)//4))
            embeddings_tsne = tsne.fit_transform(embeddings_sample)
            
            # 按真实标签着色
            scatter = axes[0].scatter(embeddings_tsne[:, 0], embeddings_tsne[:, 1], 
                                    c=y_true_sample, cmap='tab10', alpha=0.6)
            axes[0].set_title('t-SNE: True Labels')
            axes[0].legend(*scatter.legend_elements(), title="Classes", 
                         labels=[self.label_names[i] for i in range(len(self.label_names))])
            
            # 按预测标签着色
            scatter = axes[1].scatter(embeddings_tsne[:, 0], embeddings_tsne[:, 1], 
                                    c=y_pred_sample, cmap='tab10', alpha=0.6)
            axes[1].set_title('t-SNE: Predicted Labels')
            axes[1].legend(*scatter.legend_elements(), title="Classes",
                         labels=[self.label_names[i] for i in range(len(self.label_names))])
            
            # 标记错误预测
            correct_mask = y_true_sample == y_pred_sample
            axes[2].scatter(embeddings_tsne[correct_mask, 0], embeddings_tsne[correct_mask, 1], 
                          c='green', alpha=0.6, label='Correct', s=20)
            axes[2].scatter(embeddings_tsne[~correct_mask, 0], embeddings_tsne[~correct_mask, 1], 
                          c='red', alpha=0.8, label='Incorrect', s=20)
            axes[2].set_title('t-SNE: Prediction Accuracy')
            axes[2].legend()
            
        except Exception as e:
            print(f"t-SNE visualization failed: {e}")
            for ax in axes:
                ax.text(0.5, 0.5, 'Visualization failed', ha='center', va='center', 
                       transform=ax.transAxes)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.viz_dir, f'{save_name}.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()

    def save_detailed_results(self, y_true, y_pred, predictions, texts=None):
        """保存详细的预测结果"""
        results_df = pd.DataFrame({
            'true_label': y_true,
            'predicted_label': y_pred,
            'true_class': [self.label_names[i] for i in y_true],
            'predicted_class': [self.label_names[i] for i in y_pred],
            'correct': y_true == y_pred,
            'confidence': np.max(predictions, axis=1)
        })
        
        if texts is not None:
            results_df['text'] = texts
        
        # 添加预测概率
        for i, class_name in enumerate(self.label_names):
            results_df[f'prob_{class_name}'] = predictions[:, i]
        
        results_df.to_csv(os.path.join(self.viz_dir, 'detailed_results.csv'), index=False)
        
        # 保存错误案例分析
        incorrect_df = results_df[~results_df['correct']].copy()
        if len(incorrect_df) > 0:
            incorrect_df = incorrect_df.sort_values('confidence', ascending=False)
            incorrect_df.to_csv(os.path.join(self.viz_dir, 'error_analysis.csv'), index=False)

# --------- 参数定义 ---------
@dataclass
class DataTrainingArguments:
    eval_file: str = field(
        metadata={"help": "评估集 CSV 文件路径，必须包含 'medical_abstract' 和 'condition_label' 两列"}
    )
    label_file: str = field(
        metadata={"help": "标签文件 CSV 路径，必须包含 'condition_label' 和 'condition_name' 列"}
    )
    max_seq_length: int = field(default=256)
    pad_to_max_length: bool = field(default=True)
    overwrite_cache: bool = field(default=False)

@dataclass
class ModelArguments:
    model_name_or_path: str = field(
        default="bert-base-uncased",
        metadata={"help": "基础模型名称或本地路径"}
    )

# --------- 主程序入口 ---------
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

    # Step1. 载入标签映射
    labels_df = pd.read_csv(data_args.label_file)
    labels_df = labels_df.sort_values('condition_label')
    label_list = labels_df['condition_name'].tolist()
    num_labels = len(label_list)
    logger.info(f"Loaded {num_labels} labels: {label_list}")

    # Step2. 读取评估数据
    df = pd.read_csv(data_args.eval_file)
    if 'condition_label' not in df.columns or 'medical_abstract' not in df.columns:
        raise ValueError("评估数据中必须包含 'condition_label' 和 'medical_abstract' 两列")
    
    df['label'] = df['condition_label'].astype(int) - 1
    texts = df['medical_abstract'].tolist()  # 保存原始文本用于分析
    df = df.drop(columns=['condition_label'])
    raw_eval_dataset = Dataset.from_pandas(df)
    
    logger.info(f"Loaded {len(df)} evaluation samples")
    logger.info(f"Label distribution:\n{df['label'].value_counts().sort_index()}")

    # Step3. 加载模型 config & tokenizer
    config = AutoConfig.from_pretrained(model_args.model_name_or_path, num_labels=num_labels)
    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, use_fast=True)

    # Step4. 初始化带 MoE 结构的 base 模型
    base_model = BertForSequenceClassificationWithMoE(config)
    
    # 加载预训练 BERT 权重
    pretrained = AutoModelForSequenceClassification.from_pretrained(
        model_args.model_name_or_path, config=config
    )
    base_model.bert.load_state_dict(pretrained.bert.state_dict(), strict=False)
    logger.info("Loaded pretrained BERT weights")

    # Step5. 载入 LoRA Adapter 权重
    model = PeftModel.from_pretrained(base_model, training_args.output_dir)
    model.eval()
    model.to(training_args.device)
    logger.info(f"Loaded LoRA weights from {training_args.output_dir}")

    # Step6. 数据预处理
    def preprocess_fn(examples):
        tokens = tokenizer(
            examples['medical_abstract'],
            padding='max_length' if data_args.pad_to_max_length else False,
            truncation=True,
            max_length=data_args.max_seq_length
        )
        tokens['labels'] = examples['label']
        return tokens

    eval_dataset = raw_eval_dataset.map(preprocess_fn, batched=True)

    # Step7. 准备评估指标
    metric = load_metric('accuracy')
    def compute_metrics(p: EvalPrediction):
        # 处理模型可能返回元组的情况（如包含 hidden_states 等附加输出）
        logits = p.predictions[0] if isinstance(p.predictions, tuple) else p.predictions
        labels = p.label_ids
        y_pred = np.argmax(logits, axis=1)  # 在二维 logits 数组上进行 argmax
        return metric.compute(predictions=y_pred, references=labels)

    data_collator = default_data_collator if data_args.pad_to_max_length else DataCollatorWithPadding(tokenizer)

    # Step8. 创建可视化器
    visualizer = EvaluationVisualizer(training_args.output_dir, label_list)

    # Step9. 评估和可视化
    trainer = Trainer(
        model=model,
        args=training_args,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )

    logger.info("*** 开始评估 ***")
    eval_result = trainer.evaluate()

    # 获取详细预测结果
    predictions = trainer.predict(eval_dataset)
    # 处理可能的元组输出
    preds_array = predictions.predictions[0] if isinstance(predictions.predictions, tuple) else predictions.predictions
    y_pred = np.argmax(preds_array, axis=1)
    y_true = predictions.label_ids
    pred_probs = torch.softmax(torch.tensor(preds_array), dim=1).numpy()

    # 打印评估结果
    logger.info("***** Eval results *****")
    for key, value in sorted(eval_result.items()):
        logger.info(f"  {key} = {value}")

    # 生成可视化
    logger.info("*** 生成可视化 ***")
    
    # 1. 混淆矩阵
    visualizer.plot_confusion_matrix(y_true, y_pred)
    
    # 2. 分类报告
    visualizer.plot_classification_report(y_true, y_pred)
    
    # 3. 专家分析
    if hasattr(model, 'base_model') and hasattr(model.base_model.model, 'moe_layer'):
        moe_layer = model.base_model.model.moe_layer
        visualizer.plot_expert_analysis(moe_layer, y_true, y_pred)
    
    # 4. 特征可视化 (需要重新运行获取 embeddings)
    logger.info("*** 提取特征用于可视化 ***")
    embeddings_list = []
    model.eval()

    # 在循环前清理一下缓存，避免前面 evaluate/predict 残留显存
    torch.cuda.empty_cache()
    
    with torch.no_grad():
        for batch in trainer.get_eval_dataloader():
            batch = {k: v.to(training_args.device) for k, v in batch.items()}
            outputs: SequenceClassifierOutput = model(**batch)
            # outputs.hidden_states 里存放的就是 pooled_output
            pooled = outputs.hidden_states.detach().cpu().numpy()  # [batch, hidden]
            embeddings_list.append(pooled)
            del outputs
            torch.cuda.empty_cache()
    
    if embeddings_list:
        embeddings = np.vstack(embeddings_list)
        visualizer.plot_feature_visualization(embeddings, y_true, y_pred)
    
    # 5. 保存详细结果
    visualizer.save_detailed_results(y_true, y_pred, pred_probs, texts)

    # 保存评估指标
    output_eval_file = os.path.join(training_args.output_dir, "eval_results.json")
    with open(output_eval_file, "w") as writer:
        json.dump(eval_result, writer, indent=2)

    logger.info(f"评估完成! 可视化结果保存在: {visualizer.viz_dir}")
    logger.info(f"详细结果文件: {os.path.join(visualizer.viz_dir, 'detailed_results.csv')}")

if __name__ == "__main__":
    main()
