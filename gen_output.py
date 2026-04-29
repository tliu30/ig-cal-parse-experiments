import argparse
import boto3
import datasets
import dotenv
import torch
from transformers import AutoProcessor, AutoModelForCausalLM
import statistics
import time
import json
from tqdm import tqdm
from io import StringIO

import model_config

from gen_output_utils import (
    TTFTLogitsProcessor,
    LogitsProcessorList,
    RunMetrics,
    reset_memory_stats,
    peak_memory_bytes,
)

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('-f', '--out', dest="outfname")
    parser.add_argument('-m', dest="modelname")
    parser.add_argument('-d', dest="datafname")
    
    return parser.parse_args()


def benchmark_run(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt: str,
    max_new_tokens: int = 256,
) -> RunMetrics:
    device = next(model.parameters()).device
    inputs = tokenizer.apply_chat_template(
        prompt,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)
    n_prompt = inputs["input_ids"].shape[1]
    
    ttft_processor = TTFTLogitsProcessor()
    processors = LogitsProcessorList([ttft_processor])
    
    reset_memory_stats(device)
    t_start = time.perf_counter()
    
    with torch.no_grad():
      output_ids = model.generate(
          **inputs,
          max_new_tokens=max_new_tokens,
          logits_processor=processors,
          # greedy for reproducibility; swap as needed
          do_sample=False,
      )
    
    t_end = time.perf_counter()
    
    ttft = ttft_processor.first_token_time - t_start
    wall = t_end - t_start
    n_out = output_ids.shape[1] - n_prompt
    
    return RunMetrics(
        prompt_tokens=n_prompt,
        output_tokens=n_out,
        wall_time_s=wall,
        time_to_first_token_s=ttft,
        prefill_tokens_per_sec=n_prompt / ttft,
        decode_tokens_per_sec=n_out / (wall - ttft),
        peak_memory_bytes=peak_memory_bytes(device),
    )

def main(
    model,
    tokenizer,
    eval_dataset,
):
    model.eval()

    # Warmup — mandatory: first call pays JIT/CUDA init costs
    _ = benchmark_run(
        model,
        tokenizer,
        [{"role": "user", "content": "warmup prompt"}],
        max_new_tokens=16,
    )
    
    results = []
    for item in tqdm(eval_dataset):
      m = benchmark_run(
          model,
          tokenizer,
          # Strip off assistant response (i.e., the label)
          item["messages"][:-1],
      )
      results.append(vars(m))
    
    # Aggregate
    def agg(key):
        vals = [r[key] for r in results]
        return {
            "mean": statistics.mean(vals),
            "p50": statistics.median(vals),
            "p95": sorted(vals)[int(len(vals)*0.95)]
        }
    
    summary = {k: agg(k) for k in [
        "wall_time_s",
        "time_to_first_token_s",
        "prefill_tokens_per_sec",
        "decode_tokens_per_sec",
    ]}
    summary["peak_memory_gb"] = agg("peak_memory_bytes")
    
    # convert bytes → gb in summary
    for stat in summary["peak_memory_gb"].values():
        pass  # divide by 1024**3 as needed

    
    return summary


if __name__ == '__main__':
    dotenv.load_dotenv()
    s3 = boto3.client('s3')
    
    _DEVICE = torch.device('cpu')
    if torch.cuda.is_available():
        _DEVICE = torch.device('cuda')
        
    args = parse_args()
    model_name = args.modelname
    output_fname = args.outfname
    data_fname = args.datafname

    config = model_config.get_config_for_model_name(model_name)
    
    tokenizer = AutoProcessor.from_pretrained(model_name)
    model = config.auto_model_cls.from_pretrained(model_name)
    model.to(_DEVICE)

    eval_dataset = datasets.load_dataset(
        'json',
        data_files=data_fname,
        split='train[:10]',
    )

    stats_d = main(model, tokenizer, eval_dataset)

    fobj = StringIO()
    json.dump(stats_d, fobj)
    fobj.seek(0)

    print("Uploading to s3...")
    s3.upload_fileobj(fobj, 'ig-extract-asdsa', output_fname)
    print("Uploaded!")
    
