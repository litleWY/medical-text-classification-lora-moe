import logging
import os
import sys
from dataclasses import dataclass, field
from typing import Optional
from peft import get_peft_model, LoraConfig, TaskType

import numpy as np
import pandas as pd
from datasets import Dataset, load_metric
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EvalPrediction,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
    default_data_collator,
    set_seed,
)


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


def main():
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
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
    labels_df = labels_df.sort_values("condition_label")
    label_list = labels_df["condition_name"].tolist()
    num_labels = len(label_list)
    is_regression = False

    # 使用 pandas 读取训练数据
    df = pd.read_csv(data_args.train_file)

    # 确保标签列存在，并转成整数，同时减1（关键修改）
    if "condition_label" not in df.columns:
        raise ValueError("训练数据中缺少 'condition_label' 列")
    df["label"] = df["condition_label"].astype(int) - 1  # 标签减1，使标签从0开始
    df = df.drop(columns=["condition_label"])

    # 转换为 HuggingFace Dataset
    raw_dataset = Dataset.from_pandas(df)

    # 手动划分训练和验证集
    split = raw_dataset.train_test_split(test_size=data_args.validation_split_ratio, seed=training_args.seed)
    train_dataset = split["train"]
    eval_dataset = split["test"]

    # 加载模型配置、tokenizer和模型
    config = AutoConfig.from_pretrained(
        model_args.model_name_or_path,
        num_labels=num_labels,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, use_fast=True)
    base_model = AutoModelForSequenceClassification.from_pretrained(model_args.model_name_or_path, config=config)

    # 设置 LoRA 配置
    lora_config = LoraConfig(
        r=8,
        lora_alpha=32,
        target_modules=["query", "value"],  # 对 BERT 常用的是 query 和 value
        lora_dropout=0.1,
        bias="none",
        task_type=TaskType.SEQ_CLS
    )

    # 应用 LoRA 到模型
    model = get_peft_model(base_model, lora_config)

    # 打印 LoRA 的 trainable 参数信息（可选）
    model.print_trainable_parameters()

    def preprocess_function(examples):
        # 这里根据你的数据集字段改，假设文本字段叫 medical_abstract
        result = tokenizer(
            examples["medical_abstract"],
            padding="max_length" if data_args.pad_to_max_length else False,
            truncation=True,
            max_length=data_args.max_seq_length,
        )
        result["labels"] = examples["label"]
        return result

    train_dataset = train_dataset.map(preprocess_function, batched=True)
    eval_dataset = eval_dataset.map(preprocess_function, batched=True)

    metric = load_metric("accuracy")

    def compute_metrics(p: EvalPrediction):
        preds = np.argmax(p.predictions, axis=1)
        return metric.compute(predictions=preds, references=p.label_ids)

    data_collator = default_data_collator if data_args.pad_to_max_length else DataCollatorWithPadding(tokenizer)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    if training_args.do_train:
        trainer.train()
        trainer.save_model()
        trainer.save_metrics("train", trainer.evaluate(train_dataset))

    if training_args.do_eval:
        trainer.evaluate()


if __name__ == "__main__":
    main()

