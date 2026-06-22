from dataclasses import dataclass
from enum import Enum
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoModelForSeq2SeqLM, AutoModel, AutoProcessor

class ModelClass(Enum):
    CHAT = 1
    OCR = 2
    T5 = 3


@dataclass
class FormatConfig:
    model_name: str
    model_path: str | None
    model_class: ModelClass
    content_includes_images: bool
    include_system_prompt: bool
    auto_model_cls: AutoModel

    @property
    def content_is_list(self):
        return self.auto_model_cls == AutoModelForImageTextToText

    def get_processor(self):
        return AutoProcessor.from_pretrained(self.model_name)

    def get_model(self):
        return self.auto_model_cls.from_pretrained(self.model_path or self.model_name)


def get_config_for_model_name(
    model_name: str,
    include_images: bool=False,
    model_path: str=None,
):
    # Include auto model class AutoModelForImageTextToText, AutoModelForCausalLM
    match model_name:
        case "Qwen/Qwen2.5-1.5B-Instruct":
            return FormatConfig(
                model_name=model_name,
                model_path=model_path,
                model_class=ModelClass.CHAT,
                content_includes_images=False,
                include_system_prompt=True,
                auto_model_cls=AutoModelForCausalLM,
            )
        case "Qwen/Qwen3.5-0.8B":
            return FormatConfig(
                model_name=model_name,
                model_path=model_path,
                model_class=ModelClass.CHAT,
                content_includes_images=include_images,
                include_system_prompt=True,
                auto_model_cls=AutoModelForImageTextToText,
            )
        case "google/gemma-3-270m-it":
            return FormatConfig(
                model_name=model_name,
                model_path=model_path,
                model_class=ModelClass.CHAT,
                content_includes_images=False,
                include_system_prompt=False,
                auto_model_cls=AutoModelForCausalLM,
            )
        case "meta-llama/Llama-3.2-1B-Instruct":
            return FormatConfig(
                model_name=model_name,
                model_path=model_path,
                model_class=ModelClass.CHAT,
                content_includes_images=False,
                include_system_prompt=True,
                auto_model_cls=AutoModelForCausalLM,
            )
        case "HuggingFaceTB/SmolLM2-135M-Instruct":
            return FormatConfig(
                model_name=model_name,
                model_path=model_path,
                model_class=ModelClass.CHAT,
                content_includes_images=False,
                include_system_prompt=True,
                auto_model_cls=AutoModelForCausalLM,
            )
        case "HuggingFaceTB/SmolLM2-360M-Instruct":
            return FormatConfig(
                model_name=model_name,
                model_path=model_path,
                model_class=ModelClass.CHAT,
                content_includes_images=False,
                include_system_prompt=True,
                auto_model_cls=AutoModelForCausalLM,
            )
        case "datalab-to/chandra-ocr-2":
            return FormatConfig(
                model_name=model_name,
                model_path=model_path,
                model_class=ModelClass.OCR,
                content_includes_images=True,
                include_system_prompt=True,
                auto_model_cls=AutoModelForImageTextToText,
            )
        case "zai-org/GLM-OCR":
            return FormatConfig(
                model_name=model_name,
                model_path=model_path,
                model_class=ModelClass.OCR,
                content_includes_images=True,
                include_system_prompt=True,
                auto_model_cls=AutoModelForImageTextToText,
            )
        case "HuggingFaceTB/SmolVLM-256M-Instruct":
            return FormatConfig(
                model_name=model_name,
                model_path=model_path,
                model_class=ModelClass.CHAT,
                content_includes_images=include_images,
                include_system_prompt=True,
                auto_model_cls=AutoModelForImageTextToText,
            )
        case "HuggingFaceTB/SmolVLM-500M-Instruct":
            return FormatConfig(
                model_name=model_name,
                model_path=model_path,
                model_class=ModelClass.CHAT,
                content_includes_images=include_images,
                include_system_prompt=True,
                auto_model_cls=AutoModelForImageTextToText,
            )
        case "google/t5gemma-2-270m-270m":
            return FormatConfig(
                model_name=model_name,
                model_path=model_path,
                model_class=ModelClass.T5,
                content_includes_images=include_images,
                include_system_prompt=True,
                auto_model_cls=AutoModelForSeq2SeqLM,
            )
        case _:
            raise Exception(f"Do not recognize model name {model_name}")


