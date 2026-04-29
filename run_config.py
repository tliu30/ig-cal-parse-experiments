from typing import TypedDict
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM,  DataCollatorForLanguageModeling, TrainingArguments, Trainer, Seq2SeqTrainer, DataCollatorForSeq2Seq, Seq2SeqTrainingArguments
from peft import LoraConfig, TaskType, get_peft_model
from model_config import FormatConfig, ModelClass

def generate_output(config: FormatConfig, model, processor, in_data, max_tokens=1000):
    if config == ModelClass.T5:
        inputs = processor(
            text=in_data['text'],
            images=in_data.get('images'),
            return_tensors='pt',
        ).to(model.device)
    else:
        inputs = processor.apply_chat_template(
            in_data,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt"
        ).to(model.device)

    outputs = model.generate(**inputs, max_new_tokens=max_tokens)
    return processor.decode(outputs[0][inputs["input_ids"].shape[-1]:])


class LoraConfigOptions(TypedDict):
    r: int
    lora_alpha: int

def get_default_lora_config_options() -> LoraConfigOptions:
    return {
        'r': 16,
        'lora_alpha': 32,
    }

def get_lora_config(config: FormatConfig, overrides: LoraConfigOptions) -> LoraConfig:
    params = { **get_default_lora_config_options(), **overrides }

    if config.model_class == ModelClass.T5:
        return LoraConfig(
            target_modules=["q", "v"],
            task_type=TaskType.SEQ_2_SEQ_LM,
            **params,  # type: ignore
        )
    else:
        return LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            **params,  # type: ignore
        )


def get_language_model_pretrain_tokenizer(tokenizer):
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



def get_training_args(config: FormatConfig, output_dir: str, num_train_epochs: int, learning_rate: float):
    compute_params = { 'use_cpu': True }
    if torch.cuda.is_available():
        compute_params = { 'bf16': True }
     
    if config.model_class == ModelClass.T5:
        return Seq2SeqTrainingArguments(
            output_dir=output_dir,
            num_train_epochs=num_train_epochs,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=8,
            gradient_checkpointing=True,
            learning_rate=learning_rate, # higher learning rate
            logging_dir=output_dir,
            logging_strategy="steps",
            logging_steps=10,
            eval_strategy="steps",
            save_strategy="epoch",
            torch_compile=True,
            **compute_params,  # type: ignore
        )
    else:
        return TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=num_train_epochs,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=8,
            gradient_checkpointing=True,
            learning_rate=learning_rate,
            logging_dir=output_dir,
            logging_strategy="steps",
            logging_steps=10,
            eval_strategy="steps",
            save_strategy="epoch",
            torch_compile=True,
            **compute_params,  # type: ignore
        )


def get_trainer(config: FormatConfig, model, processor, training_args: TrainingArguments, train_dataset, eval_dataset):
    if config.model_class == ModelClass.T5:
        data_collator = DataCollatorForSeq2Seq(
            processor,
            model=model,
            # we want to ignore tokenizer pad token in the loss
            label_pad_token_id=-100,
            pad_to_multiple_of=8,
        )
        return Seq2SeqTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processor,
            data_collator=data_collator,
        )
    else:
        return Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processor,
            data_collator=DataCollatorForLanguageModeling(processor, mlm=False),
        )
