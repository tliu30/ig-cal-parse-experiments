from transformers import AutoTokenizer, AutoModelForCausalLM,  DataCollatorForLanguageModeling, TrainingArguments, Trainer
from peft import LoraConfig, TaskType, get_peft_model
import argparse
import boto3
import datasets
import dotenv
import torch
import json
import logging
import os
import tarfile

_RANK = 16

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--out', dest="outdir")
    parser.add_argument('-m', dest="modelname")
    parser.add_argument('-d', dest="datafname")
    
    return parser.parse_args()

def transform_and_tokenize(tokenizer):
    def _f(batch):
        """Only works with batched=True when mapping on dataset"""
        messages = batch["messages"]   # [{"role": "user", ...}, {"role": "assistant", ...}]

        # Tokenize the full conversation
        full = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, padding=True)
        
        # Tokenize everything except the last assistant turn to find the mask boundary
        prompt_only = tokenizer.apply_chat_template([x[:-1] for x in messages], tokenize=True, add_generation_prompt=True, padding=True)

        labels = [
            [-100] * len(prompt_only_i) + full_i[len(prompt_only_i):]
            for full_i, prompt_only_i in zip(full['input_ids'], prompt_only['input_ids'])
        ]

        return {"input_ids": full['input_ids'], "attention_mask": full['attention_mask'], "labels": labels}
    return _f

# WHAT'S THE PARAM TO MASK ALL BUT ASSISTANT

def main(model, tokenizer, raw_dataset, training_args):
    dataset = raw_dataset.map(
        transform_and_tokenize(tokenizer),
        batched=True,
        remove_columns=raw_dataset.column_names,
    )
    # Ensure a deterministic split
    dataset = dataset.train_test_split(test_size=0.1, shuffle=False)

    peft_config = LoraConfig(
        r=_RANK,  # rank 2 matrix should be fine for this
        lora_alpha=32,
        task_type=TaskType.CAUSAL_LM,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        processing_class=tokenizer,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    trainer.train()
    
    return trainer



if __name__ == '__main__':
    dotenv.load_dotenv()
    s3 = boto3.client('s3')
    
    _DEVICE = torch.device('cpu')
    if torch.cuda.is_available():
        _DEVICE = torch.device('cuda')
        
    args = parse_args()
    model_name = args.modelname
    output_dir = args.outdir
    data_fname = args.datafname

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.to(_DEVICE)

    ft_dataset = datasets.load_dataset(
        'json',
        data_files=data_fname,
        split='train',
    )

    compute_params = { 'use_cpu': True }
    if torch.cuda.is_available():
        compute_params = { 'bf16': True }
        
    # Most of these were left on values copied from a huggingface tutorial
    # only modified ones were num train epochs and learning rate
    training_args = TrainingArguments(
        output_dir=output_dir,
        # Originally run for 600 epochs; could probably get away with less
        num_train_epochs=20,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        gradient_checkpointing=True,
        learning_rate=5e-5,
        logging_steps=10,
        eval_strategy="steps",
        save_strategy="steps",
        save_steps=0.05,
        # save_only_model=True,
        # load_best_model_at_end=True,
        torch_compile=True,
        **compute_params,
    )

    trainer = main(model, tokenizer, ft_dataset, training_args)

    with open(os.path.join(output_dir, 'log_history.json'), 'w') as f:
        json.dump(trainer.state.log_history, f)
    
    gzip_fname = output_dir.rstrip(os.path.sep) + '.tgz'
    with tarfile.open(gzip_fname, "w:gz") as tar:
        tar.add(output_dir, arcname=os.path.basename(output_dir))

    print("Uploading to s3...")
    with open(gzip_fname, 'rb') as fobj:
        s3.upload_fileobj(fobj, 'ig-extract-asdsa', gzip_fname)
    print("Uploaded!")
