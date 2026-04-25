from dataclasses import dataclass
import time
import torch
from transformers import LogitsProcessor, LogitsProcessorList

class TTFTLogitsProcessor(LogitsProcessor):
    def __init__(self):
        self.first_token_time: float | None = None

    def __call__(self, input_ids, scores):
        if self.first_token_time is None:
            self.first_token_time = time.perf_counter()
        return scores

# Peak memory — reset stats before the call, read after:

def reset_memory_stats(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

def peak_memory_bytes(device) -> int:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device)
    # CPU fallback via psutil
    import psutil, os
    return psutil.Process(os.getpid()).memory_info().rss       

@dataclass
class RunMetrics:
    prompt_tokens: int
    output_tokens: int
    wall_time_s: float
    time_to_first_token_s: float
    prefill_tokens_per_sec: float   # prompt tokens / TTFT
    decode_tokens_per_sec: float    # output tokens / (wall_time - TTFT)
    peak_memory_bytes: int
