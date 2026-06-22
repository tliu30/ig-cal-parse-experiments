import datetime
import os
import json
from dataclasses import dataclass
from enum import Enum, auto
from typing import TypedDict, Mapping, NotRequired
from PIL import Image, ImageFile
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoModelForSeq2SeqLM, AutoModel

from model_config import FormatConfig, ModelClass, get_config_for_model_name

class MessageContentText(TypedDict):
    type: str
    text: str

class MessageContentImage(TypedDict):
    type: str

MessageContentItem = MessageContentText | MessageContentImage


MessageContentList = list[MessageContentItem]
MessageContent = str | MessageContentList


class Message(TypedDict):
    role: str
    content: MessageContent

class PreparedInputs(TypedDict):
    text: str | list[Message]
    images: list[ImageFile.ImageFile] | None


@dataclass
class PostData:
    text: str
    image_paths: list[str]
    images: list[ImageFile.ImageFile]
    annotation: str
    shortcode: str

    @staticmethod
    def simple_format_user_text_prompt(d: Mapping):
        day_of_week = datetime.datetime.fromisoformat(d["extractedAt"]).strftime("%A")
        return "\n\n".join([
            "Extract all events from this Instagram post. Return ONLY a JSON array.",
            f"##Current date:\n{day_of_week}, {d["extractedAt"]}",
            f"## Post Caption\n{d["caption"]}",
            f"## OCR Text (from images)\n\n{"\n\n".join(
                f"### Image {i}\n" + subd.get("ocrAccurate") for i, subd in enumerate(d["images"])
            )}",
        ])

    @classmethod
    def load_from_dir(cls, path: str, labels_filename: str='claude-labels.json') -> 'PostData':
        labels = json.load(open(os.path.join(path, labels_filename), 'r'))
        post_data = json.load(open(os.path.join(path, 'manifest.json'), 'r'))
        shortcode = os.path.split(path.strip(os.path.sep))[-1]

        image_paths = [os.path.join(path, d['filename']) for d in post_data.get('images', [])]

        # NOTE THAT ALL IMAGES ARE RESIZED
        images = []
        for fname in image_paths:
            im = Image.open(fname)
            l, w = im.size
            new_size = (int(l / 4), int(w / 4))
            images.append(im.resize(new_size))

        return PostData(
            text=cls.simple_format_user_text_prompt(post_data),
            image_paths=image_paths,
            images=images,
            annotation=json.dumps(labels['events']),
            shortcode=shortcode,
        )


def _get_system_prompt() -> str:
    return open('SYSTEM_PROMPT.txt').read()


def _generate_content(config: FormatConfig, text: str, num_images: int = 0) -> MessageContent:
    if config.content_is_list:
        content_items: list[MessageContentItem] = []
        if text:
            content_items.append({ "type": "text", "text": text })

        if config.content_includes_images:
            if num_images > 0:
                for _ in range(num_images):
                    content_items.append({ "type": "image" })
        return content_items
    else:  # assume if not a list, is always string
        return text


def generate_inputs(config: FormatConfig, post_data: PostData) -> PreparedInputs:
    if config.model_class == ModelClass.T5:
        image_keys = ""
        if config.content_includes_images:
            image_keys = "Images: " + ", ".join(['<start_of_image>'] * len(post_data.images))

        return {
            "text": f"Extract the event description, startDatetime, endDatetime, and location in JSON format:\n\n{post_data.text}\n\n{image_keys}\n\nOutput: ",
            "images": post_data.images if config.content_includes_images else [],
            "shortcode": post_data.shortcode,
        }

    messages: list[Message] = []
    if config.model_class == ModelClass.CHAT:
        if config.include_system_prompt:
            messages.append({ "role": "system", "content": _generate_content(config, _get_system_prompt()) })
            messages.append({ "role": "user", "content": _generate_content(config, post_data.text, num_images=len(post_data.images)) })
        else:
            mod_content = (
                f"{_get_system_prompt()}\n" +
                f"Now extract an event from this post:\n\n" +
                f"{_generate_content(config, post_data.text, num_images=len(post_data.images))}"
            )
            messages.append({ "role": "user", "content": mod_content})
    elif config.model_class == ModelClass.OCR:
        if config.model_name == "datalab-to/chandra-ocr-2":
            # NOTE: NO PROMPT PROVIDED
            messages.append({ "role": "user", "content": _generate_content(config, "", num_images=len(post_data.images))})
        elif config.model_name == "zai-org/GLM-OCR":
            user_text_prompt = """请按下列JSON格式输出图中信息:
                {
                    "events": [
                        {
                            "description": "",
                            "datetimeStart": "",
                            "datetimeEnd": "",
                            "location": ""
                        },
                        ...
                    ]
                }
            """
            messages.append({ "role": "user", "content": _generate_content(config, user_text_prompt, num_images=len(post_data.images))})
    else:
        raise ValueError(f"Do not recognize model class {config.model_class}")

    return {
        "text": messages,
        "images": post_data.images if config.content_includes_images else None,
        "shortcode": post_data.shortcode,
    }


def generate_labels(config: FormatConfig, post_data: PostData) -> list[Message] | str:
    if config.model_class == ModelClass.T5:
        return json.dumps(post_data.annotation)
    else:
        return [{ "role": "assistant", "content": _generate_content(config, post_data.annotation) }]

