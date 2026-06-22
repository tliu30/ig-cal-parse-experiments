from typing import TypedDict
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM,  DataCollatorForLanguageModeling, TrainingArguments, Trainer, Seq2SeqTrainer, DataCollatorForSeq2Seq, Seq2SeqTrainingArguments, AutoModelForImageTextToText, AutoModelForSeq2SeqLM
from peft import LoraConfig, TaskType, get_peft_model
from model_config import FormatConfig, ModelClass
from trl import SFTConfig, SFTTrainer
from trl.trainer.sft_trainer import DataCollatorForVisionLanguageModeling, DataCollatorForLanguageModeling


def get_input_iter_for_eval(config: FormatConfig, processor, in_data):
    if isinstance(in_data, dict):
        in_data = [{k: in_data[k][i] for k in in_data.keys()} for i in range(len(in_data['text']))]
    
    for x in in_data:
        if config.auto_model_cls == AutoModelForSeq2SeqLM:
            if config.content_includes_images:
                yield x['shortcode'], processor(text=x['text'], images=x['images'], return_tensors='pt')
            else:
                yield x['shortcode'], processor(text=x['text'], return_tensors='pt')
        elif config.auto_model_cls == AutoModelForCausalLM:
            # Assume just one assistant
            mod_text = [message for message in x['text'] if message['role'] != 'assistant']
            templated = processor.apply_chat_template(
                mod_text, 
                add_generation_prompt=True,
                enable_thinking=False,
                tokenize=False,
            )
            yield x['shortcode'], processor(text=templated, return_tensors='pt')
        elif config.auto_model_cls == AutoModelForImageTextToText:
            # Assume just one assistant
            mod_text = [message for message in x['text'] if message['role'] != 'assistant']
            templated = processor.apply_chat_template(
                mod_text,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            yield x['shortcode'], processor(text=templated, images=x['images'], return_tensors='pt')
            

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
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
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


class TrainingArgOptions(TypedDict):
    output_dir: str
    num_train_epochs: int
    learning_rate: float
    

def get_training_args(config: FormatConfig, training_arg_options: TrainingArgOptions):
    compute_params = { 'use_cpu': True }
    if torch.cuda.is_available():
        compute_params = { 'bf16': True }

    # NOTE: [transformers] `logging_dir` is deprecated and will be removed in v5.2. Please set `TENSORBOARD_LOGGING_DIR` instead.
     
    if config.model_class == ModelClass.T5:
        return Seq2SeqTrainingArguments(
            output_dir=training_arg_options['output_dir'],
            dataloader_pin_memory=False,
            num_train_epochs=training_arg_options['num_train_epochs'],
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=8,
            gradient_checkpointing=True,
            learning_rate=training_arg_options['learning_rate'],
            logging_strategy="steps",
            logging_steps=10,
            eval_strategy="steps",
            save_strategy="epoch",
            torch_compile=True,
            **compute_params,  # type: ignore
        )
    else:
        return SFTConfig(
            output_dir=training_arg_options['output_dir'],
            dataloader_pin_memory=False,
            num_train_epochs=training_arg_options['num_train_epochs'],
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=8,
            gradient_checkpointing=True,
            learning_rate=training_arg_options['learning_rate'],
            logging_strategy="steps",
            logging_steps=10,
            eval_strategy="steps",
            save_strategy="epoch",
            **compute_params,  # type: ignore
        )


def t5_collator(config, processor):
    """input is text, images, labels"""
    def _f(x):
        if not x:
            return []
            
        d = {"text": [], "images": [], "labels": []}

        if type(x) == dict:
            n = len(x['text'])
            x = [{ k: x[k][i] for k in x } for i in range(n)]

        for _x in x:
            d["text"].append(_x["text"])
            d["labels"].append(_x["labels"])
            d["images"].append(_x["images"])

        if config.content_includes_images:
            first_pass = processor(text=d["text"], images=d["images"], padding=True, return_tensors="pt")
        else:
            first_pass = processor(text=d["text"], padding=True, return_tensors="pt")
        first_pass['labels'] = processor(text=d['labels'], images=None, return_tensors='pt', padding=True)['input_ids']
                
        return first_pass
    return _f


def text_only_collator(config, processor):
    """For causal lm models (text only, not multimodal)"""

    def prepro_chat_only(processor, batch):
        """Expects inputs "text" """
        # Get input ids
        templated = processor.apply_chat_template(
            # [x["text"] for x in batch],
            batch["text"],
            add_generation_prompt=False,
            tokenize=False,
        )
        input_ids = processor(
            text=templated,
            return_tensors='pt',
            padding=True,
        )["input_ids"]

        # Get prompt length in tokens (excluding assistant response)
        # non_assistant_chats = [x["text"][:-1] for x in batch]
        non_assistant_chats = [x[:-1] for x in batch["text"]]
        non_assistant_tokens = processor.apply_chat_template(
            non_assistant_chats,
            add_generation_prompt=True,
            tokenize=True,
        )["input_ids"]

        # Count left padding
        tokens = processor.apply_chat_template(
            # [x["text"] for x in batch],
            batch["text"],
            add_generation_prompt=False,
            tokenize=True,
        )['input_ids']
        n_left_pad_tokens = [0] * len(tokens)
        if processor.padding_side == "left":
            max_num_tokens = max(len(x) for x in tokens)
            n_left_pad_tokens = [max_num_tokens - len(x) for x in tokens]

        # Sum to get full length of prompt (prompt length + left padding)
        mask_ixes = [len(x) + y for x, y in zip(non_assistant_tokens, n_left_pad_tokens)]

        # Create a mask that is only 1 in the assistant response
        assistant_masks = torch.zeros(*input_ids.shape)
        for i, mask_ix in enumerate(mask_ixes):
            assistant_masks[i, mask_ix:] = 1
    
        return [
            { "input_ids": input_ids[i, :], "assistant_masks": assistant_masks[i, :]}
            for i in range(input_ids.shape[0])
        ]

    collator = DataCollatorForLanguageModeling(-100, completion_only_loss=True)

    def _f(x):
        return collator(prepro_chat_only(processor, x))

    return _f

    
def setup_trainer(
    config: FormatConfig,
    model,
    processor,
    train_dataset,
    eval_dataset,
    lora_config_options: LoraConfigOptions,
    training_arg_options: TrainingArgOptions,
):
    lora_conf = get_lora_config(config, lora_config_options)
    training_args = get_training_args(config, training_arg_options)
    
    if config.auto_model_cls == AutoModelForSeq2SeqLM:
        postprocessing = lambda x: {
            "images": x["images"] if config.content_includes_images else [],
            "labels": x["label"],
        }
        train_dataset = train_dataset.map(postprocessing, batched=False, remove_columns=["label"])
        eval_dataset = eval_dataset.map(postprocessing, batched=False, remove_columns=["label"])
        
        model = get_peft_model(model, lora_conf)
        
        return Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processor,
            data_collator=t5_collator(config, processor),
        )
    elif config.auto_model_cls == AutoModelForCausalLM:
        model = get_peft_model(model, lora_conf)
        collator = text_only_collator(config, processor)
        return Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset.map(collator, batched=True),
            eval_dataset=eval_dataset.map(collator, batched=True),
            processing_class=processor,
            # data_collator=collator,
            # peft_config=lora_conf,
        )
    elif config.auto_model_cls == AutoModelForImageTextToText:
        postprocessing = lambda x: {
            "prompt": x["text"][:-1],
            "completion": x["text"][-1:],
            "images": x["images"] if config.content_includes_images else [],
        }
        train_dataset = train_dataset.map(postprocessing, batched=False, remove_columns=["text"])
        eval_dataset = eval_dataset.map(postprocessing, batched=False, remove_columns=["text"])
        
        return SFTTrainer(
            model=model,
            args=training_args,
            # Expects inputs "prompt", "completion", "images"
            data_collator=DataCollatorForVisionLanguageModeling(processor, completion_only_loss=True),
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processor,
            peft_config=lora_conf,
        )
        