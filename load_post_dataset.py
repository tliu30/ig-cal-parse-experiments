"""We presume the data is stored in a directory with the format

root_dir/
    - uuid-for-post-0/
        - manifest.json
        - claude-labels.json
        - image0.png
        - ...
    - uuid-for-post-1/
    - ...
    - splits.json (with keys { train, test, eval })

We then build HuggingFace Datasets with attr "messages"; these messages
are the full conversations; they are not tokenized, etc.
"""
import os
import json

from datasets import Dataset
from datasets import DatasetDict

import formatter
from model_config import FormatConfig, ModelClass

def get_splits(path_to_dir: str):
    return json.load(open(os.path.join(path_to_dir, 'splits.json')))


def get_hf_dataset_from_ids(
    path_to_dir: str,
    config: FormatConfig,
    ids: str,
    include_labels: bool = False,
    labels_filename: str ='claude-labels.json',
):
    data = []
    n_failed = 0
    for _id in ids:
        try:
            post_data = formatter.PostData.load_from_dir(
                os.path.join(path_to_dir, _id),
                labels_filename=labels_filename,
            )
    
            data_d = {**formatter.generate_inputs(config, post_data)}  # type: ignore
            if include_labels:
                if config.model_class == ModelClass.T5:
                    data_d['label'] = formatter.generate_labels(config, post_data)
                else:
                    data_d['text'] += formatter.generate_labels(config, post_data)
            data.append(data_d)
        except Exception:
            n_failed += 1
            print(f"Failed to load! {_id}")
            pass

    print(f"nfailed {n_failed}")
        
    return Dataset.from_list(data)


def get_eval_dataset(path_to_dir: str, config: FormatConfig):
    eval_ids = get_splits(path_to_dir)['eval']
    return get_hf_dataset_from_ids(path_to_dir, config, eval_ids, labels_filename='claude-labels.json')


def get_training_dataset(path_to_dir: str, config: FormatConfig):
    splits = get_splits(path_to_dir)
    return DatasetDict({
        "train": get_hf_dataset_from_ids(path_to_dir, config, splits['train'], include_labels=True),
        "test": get_hf_dataset_from_ids(path_to_dir, config, splits['test'], include_labels=True),
    })

