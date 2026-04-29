# srun -N 4 --ntasks=4 --partition=ds256 --qos=ds256_qos --reservation=team09_20260416_1200 -t 03:20:00 /apps/run_wrapper.sh /scratch/suhaskamath/a2p2_v0.1_parallelmaxxing.py > /scratch/suhaskamath/logs/p2_op_final.log 2>&1
'''
## DS256 - Scalable Systems for Data Science | Jan 2026
# Assignment 2: LLM Distributed Training with DeepSpeed
# Part 2: Distributed Training & Evaluation
'''

import os
import subprocess
import time
import datetime
import random
import json
import numpy as np
import torch
import torch.distributed as dist
import deepspeed
import socket
import math
import re
import signal
import shutil
import hashlib
import torch.nn as nn
from datasets import DatasetDict, load_from_disk
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, default_data_collator
from deepspeed.pipe import PipelineModule

# ──────────────────────────────────────────────────────
# DIRECTORY CONFIGURATION
# ──────────────────────────────────────────────────────
shared_dir = "/mnt/data/ds256_2026/as2"
final_test_dataset = os.path.join(shared_dir, "test_dataset")
GPT2_CONFIG_DIR = os.path.join(shared_dir, "model_config")

BASE_DIR = os.path.abspath("/scratch/suhaskamath/")
out_train_dataset = os.path.join(BASE_DIR, "train_dataset")
final_train_dataset = os.path.join(out_train_dataset, "final")
TORCH_EXTENSIONS_DIR = os.path.join(BASE_DIR, ".torch_extensions")
TRITON_CACHE_DIR = os.path.join(BASE_DIR, ".triton_cache")

os.makedirs(final_train_dataset, exist_ok=True)
os.makedirs(TORCH_EXTENSIONS_DIR, exist_ok=True)
os.makedirs(TRITON_CACHE_DIR, exist_ok=True)

os.environ["TORCH_EXTENSIONS_DIR"] = TORCH_EXTENSIONS_DIR
os.environ["TRITON_CACHE_DIR"] = TRITON_CACHE_DIR
DS_CONFIG_PATH = os.path.join(BASE_DIR, "ds_config.json")

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)
block_size = 512

# =========================================================================
# REBUILT PIPELINE CLASSES (STRICTLY FLOAT TENSORS ONLY)
# =========================================================================

class _PipeEmbeddingLayer(nn.Module):
    def __init__(self, wte, wpe, drop):
        super().__init__()
        self.wte = wte
        self.wpe = wpe
        self.drop = drop

    def forward(self, args):
        input_ids = args[0] if isinstance(args, tuple) else args
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        elif input_ids.dim() > 2:
            input_ids = input_ids.view(-1, input_ids.size(-1))
            
        position_ids = torch.arange(0, input_ids.size(1), device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(input_ids.size(0), -1)
        hidden_states = self.wte(input_ids) + self.wpe(position_ids)
        return (self.drop(hidden_states),)

class _PipeBlockLayer(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, args):
        # Extract until we get a tensor
        while isinstance(args, tuple) or isinstance(args, list):
            args = args[0]
            
        hidden_states = args
        
        if hidden_states.dim() == 2:
            hidden_states = hidden_states.unsqueeze(0)
        elif hidden_states.dim() > 3:
            hidden_states = hidden_states.view(-1, hidden_states.size(-2), hidden_states.size(-1))
            
        # Pass attention_mask=None to force native GPT-2 causal masking
        hidden_states = self.block(hidden_states, attention_mask=None, use_cache=False)[0]
        return (hidden_states,)

class _PipeLossLayer(nn.Module):
    def __init__(self, ln_f, lm_head):
        super().__init__()
        self.ln_f = ln_f
        self.lm_head = lm_head
        self.loss_fct = nn.CrossEntropyLoss(ignore_index=-100)

    def forward(self, packed):
        hidden_states, labels = packed[0], packed[1] if len(packed) > 1 else packed[0]
        
        while isinstance(hidden_states, tuple) or isinstance(hidden_states, list):
            hidden_states = hidden_states[0]
        while isinstance(labels, tuple) or isinstance(labels, list):
            labels = labels[0]
            
        if hidden_states.dim() == 2:
            hidden_states = hidden_states.unsqueeze(0)
        elif hidden_states.dim() > 3:
            hidden_states = hidden_states.view(-1, hidden_states.size(-2), hidden_states.size(-1))
            
        if labels.dim() == 1:
            labels = labels.unsqueeze(0)
        elif labels.dim() > 2:
            labels = labels.view(-1, labels.size(-1))
            
        hidden_states = self.ln_f(hidden_states)
        logits = self.lm_head(hidden_states)
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        return self.loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.reshape(-1))

def _pipeline_collate(features):
    batch = default_data_collator(features)
    if "labels" not in batch and "input_ids" in batch:
        batch["labels"] = batch["input_ids"].clone()
    # Strip attention_mask entirely. Yield (inputs, labels) nested tuple
    return (batch["input_ids"], batch["labels"])

def _infinite_loader(loader):
    while True:
        for _batch in loader:
            yield _batch

# =========================================================================
# STEP 3: DISTRIBUTED TRAINING
# =========================================================================

def step_3_training():
    now_dt = datetime.datetime.now()
    checkpoint_dir = os.path.join(BASE_DIR, "checkpoints", now_dt.strftime("%Y-%m-%d"), now_dt.strftime("%H-%M-%S"))
    hf_output_dir  = os.path.join(BASE_DIR, "gpt2_trained", now_dt.strftime("%Y-%m-%d"), now_dt.strftime("%H-%M-%S"))

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    def _dist_barrier():
        if torch.cuda.is_available(): dist.barrier(device_ids=[local_rank])
        else: dist.barrier()

    if rank == 0:
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(hf_output_dir, exist_ok=True)
    _dist_barrier()

    ds_obj = load_from_disk(final_train_dataset)
    train_dataset = ds_obj["train"] if isinstance(ds_obj, DatasetDict) else ds_obj
    tensor_columns = [c for c in ["input_ids", "attention_mask", "labels"] if c in train_dataset.column_names]
    train_dataset.set_format(type="torch", columns=tensor_columns)

    # Hardcoded Hyperparameters
    micro_batch_size = 32
    learning_rate = 1e-4
    max_steps = 1200
    num_workers = 2 # Reduced to prevent CPU starvation
    log_every = 50
    parallelism_mode = "pipeline_parallel"
    pipeline_parallel_stages = max(2, int(os.environ.get("A2_PIPELINE_STAGES", "2")))
    pipeline_micro_batches = max(1, int(os.environ.get("A2_PIPELINE_MICRO_BATCHES", "4")))

    def _now_iso(): return datetime.datetime.utcnow().isoformat() + "Z"

    def _run_pipeline_parallel_training():
        if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
        if world_size < pipeline_parallel_stages: raise RuntimeError("WORLD_SIZE < A2_PIPELINE_STAGES")
        
        pp_dir = os.path.join(checkpoint_dir, "pipeline_parallel")
        if rank == 0: os.makedirs(pp_dir, exist_ok=True)
        _dist_barrier()

        model_config = AutoConfig.from_pretrained(GPT2_CONFIG_DIR)
        base_model = AutoModelForCausalLM.from_config(model_config)
        transformer = base_model.transformer

        # Build pipeline topology natively
        pipe_layers = [_PipeEmbeddingLayer(transformer.wte, transformer.wpe, transformer.drop)]
        for block in transformer.h:
            pipe_layers.append(_PipeBlockLayer(block))
        pipe_layers.append(_PipeLossLayer(transformer.ln_f, base_model.lm_head))

        pipe_model = PipelineModule(
            layers=pipe_layers,
            num_stages=pipeline_parallel_stages,
            partition_method="parameters",
            activation_checkpoint_interval=0,
        )

        data_parallel_replicas = max(1, world_size // pipeline_parallel_stages)
        data_parallel_rank = rank // pipeline_parallel_stages
        sampler_pp = DistributedSampler(train_dataset, num_replicas=data_parallel_replicas, rank=data_parallel_rank, shuffle=True, drop_last=True)
        
        pipeline_grad_accum_steps = max(1, pipeline_micro_batches)
        
        train_loader_pp = DataLoader(
            train_dataset, batch_size=micro_batch_size * pipeline_grad_accum_steps, sampler=sampler_pp,
            collate_fn=_pipeline_collate, drop_last=True, num_workers=num_workers,
            pin_memory=True, persistent_workers=(num_workers > 0),
        )

        ds_config_pp = {
            "train_micro_batch_size_per_gpu": micro_batch_size,
            "gradient_accumulation_steps": pipeline_grad_accum_steps,
            "optimizer": {"type": "AdamW", "params": {"lr": learning_rate, "torch_adam": True}},
            "fp16": {"enabled": True},
            "zero_optimization": {"stage": 0},
            "steps_per_print": 100,
            "pipeline": {"seed_layers": True, "activation_checkpoint_interval": 0},
        }

        if rank == 0:
            with open(DS_CONFIG_PATH, "w", encoding="utf-8") as f:
                json.dump(ds_config_pp, f, indent=2)
        _dist_barrier()

        engine, _, _, _ = deepspeed.initialize(
            model=pipe_model,
            model_parameters=[p for p in pipe_model.parameters() if p.requires_grad],
            config=ds_config_pp,
        )
        engine.train()

        data_iter = iter(_infinite_loader(train_loader_pp))
        global_step = 0
        loss_sum = 0.0
        loss_count = 0.0
        stage_t0 = time.time()

        while True:
            if max_steps > 0 and global_step >= max_steps: break

            loss = engine.train_batch(data_iter=data_iter)
            loss_val = float(loss.detach().float().item()) if torch.is_tensor(loss) else 0.0

            loss_tensor = torch.tensor([loss_val], dtype=torch.float64, device=device)
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.MAX)
            loss_val_global = float(loss_tensor.item())

            loss_sum += loss_val_global
            loss_count += 1.0
            global_step += 1

            if rank == 0 and global_step % log_every == 0:
                elapsed_s = max(time.time() - stage_t0, 1e-6)
                tokens_per_step = micro_batch_size * block_size * pipeline_grad_accum_steps * data_parallel_replicas
                throughput = (global_step * tokens_per_step) / elapsed_s
                print(f"[PIPELINE-PARALLEL] step={global_step} loss={loss_val_global:.4f} throughput_tokens_per_s_approx={throughput:.2f}")

        engine.save_checkpoint(
            pp_dir, tag=f"pipe_final_step_{global_step}",
            client_state={"global_step": global_step, "saved_at": _now_iso(), "parallelism_mode": "pipeline_parallel"}
        )

        if rank == 0:
            elapsed = time.time() - stage_t0
            summary = {
                "parallelism_mode": "pipeline_parallel",
                "global_steps": global_step,
                "avg_train_loss": (loss_sum / max(loss_count, 1.0)),
                "total_training_time_s": elapsed,
            }
            with open(os.path.join(pp_dir, "pipeline_parallel_metrics.json"), "w") as f:
                json.dump(summary, f, indent=2)
            print(f"[PIPELINE-PARALLEL] Complete: {json.dumps(summary)}")

        del engine
        del pipe_model
        torch.cuda.empty_cache()
        _dist_barrier()

    if rank == 0: print(">>> Running Step 3 in pipeline_parallel mode (DeepSpeed PipelineModule).")
    _run_pipeline_parallel_training()
    return checkpoint_dir


# =========================================================================
# MAIN EXECUTION BLOCK
# =========================================================================
if __name__ == "__main__":
    os.environ["RANK"] = os.environ["SLURM_PROCID"]
    os.environ["WORLD_SIZE"] = os.environ["SLURM_NTASKS"]
    os.environ["LOCAL_RANK"] = os.environ["SLURM_LOCALID"]

    master = subprocess.getoutput("scontrol show hostnames $SLURM_NODELIST | head -n 1")
    os.environ["MASTER_ADDR"] = master
    os.environ.setdefault("MASTER_PORT", "29500")

    # Native PyTorch + DeepSpeed backend initialization
    dist.init_process_group(backend="nccl")
    deepspeed.init_distributed(dist_backend="nccl")
    print(f"INIT DONE: {socket.gethostname()} rank {dist.get_rank()}")

    t_start = time.time()
    print(">>> Starting ML Assignment 2 Pipeline (Part 2)...")

    if not os.path.exists(final_train_dataset):
        raise FileNotFoundError("Missing preprocessed dataset.")

    checkpoint_dir = step_3_training()

    print(f"Part 2 Complete! Execution Time: {time.time() - t_start:.2f}s")
    dist.destroy_process_group()