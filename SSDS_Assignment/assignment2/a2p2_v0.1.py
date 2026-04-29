# srun -N 1 --ntasks=1 --partition=ds256 --qos=ds256_qos --reservation=team09_20260412_1200 -t 03:55:00 /apps/run_wrapper.sh /scratch/suhaskamath/a2p2_v0.1.py > /scratch/suhaskamath/p2_op6.log 2>&1
'''
## DS256 - Scalable Systems for Data Science | Jan 2026
# Assignment 2: LLM Distributed Training with DeepSpeed
# Part 2: Distributed Training & Evaluation

#### Posted on: 03/04/2026
#### Deadline: 17/04/2026

### Common Instructions
----
* You must ONLY edit regions that are clearly marked for modification.
* **DO NOT MODIFY other regions**. This can cause the evaluation script to break and you **WILL** be penalized or get **ZERO** points.
* You MUST NOT use the string **###!@** anywhere in your code or comments. We will be using this special substring for pattern matching during evaluations.
* You may declare **all** your valid imports and user-defined functions in the regions provided.

### Academic Integrity
----
The assignment must be completed by yourself and your teammate without any assistance from others or from online sources, ChatGPT, Copilot, etc.
If **any cases of plagiarism are detected, you may get a failing grade in the course and/or be reported to the Institute for further action**.

### Submission Guidelines (Part 2)
----
1. This script assumes the dataset was fully preprocessed by Part 1 and lives in your `BASE_DIR`. (See Part 1 script for more details) Launch configuration provided at the end of the script.

### Pipeline Steps (Part 2)
| Step | Name | Description |
|-------|------|-------------|
| 3 | Distributed Training | Train GPT-2 Mini from scratch using DeepSpeed and log benchmarks |
| 4 | Evaluation | Evaluate trained checkpoints on test dataset (Perplexity & Sample generation) |
'''

# ──────────────────────────────────────────────────────
# START: DO NOT MODIFY THIS SECTION (IMPORT STATEMENTS)
# ──────────────────────────────────────────────────────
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
# ──────────────────────────────────────────────────────
# END: DO NOT MODIFY THIS SECTION (IMPORT STATEMENTS)
# ──────────────────────────────────────────────────────



# ──────────────────────────────────────────────────────
# START: OTHER IMPORT STATEMENTS (ALLOWED TO MODIFY)
# ──────────────────────────────────────────────────────

# Add your import statements here
import re
import signal
import shutil
import hashlib
from datasets import DatasetDict, load_from_disk
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, default_data_collator

# ──────────────────────────────────────────────────────
# END: OTHER IMPORT STATEMENTS (ALLOWED TO MODIFY)
# ──────────────────────────────────────────────────────

# ──────────────────────────────────────────────────────
# START: DO NOT MODIFY THIS SECTION (Shared dataset path)
# ──────────────────────────────────────────────────────

# Shared read-only directory containing the dataset and configs
shared_dir = "/mnt/data/ds256_2026/as2"

final_test_dataset = os.path.join(shared_dir, "test_dataset")

# Model path
GPT2_CONFIG_DIR = os.path.join(shared_dir, "model_config")

# ──────────────────────────────────────────────────────
# END: DO NOT MODIFY THIS SECTION (Shared dataset path)
# ──────────────────────────────────────────────────────

# ──────────────────────────────────────────────────────
# START: MODIFY THE PATH (Local output directories, ALLOWED TO MODIFY)
# ──────────────────────────────────────────────────────

# Local output directories (relative to working directory)
BASE_DIR = os.path.abspath("/scratch/suhaskamath/")

out_train_dataset = os.path.join(BASE_DIR, "train_dataset")
tokenized_train_dataset = os.path.join(out_train_dataset, "tokenized")
final_train_dataset = os.path.join(out_train_dataset, "final")
TORCH_EXTENSIONS_DIR = os.path.join(BASE_DIR, ".torch_extensions")
TRITON_CACHE_DIR = os.path.join(BASE_DIR, ".triton_cache")

os.makedirs(out_train_dataset, exist_ok=True)
os.makedirs(tokenized_train_dataset, exist_ok=True)
os.makedirs(final_train_dataset, exist_ok=True)
os.makedirs(TORCH_EXTENSIONS_DIR, exist_ok=True)
os.makedirs(TRITON_CACHE_DIR, exist_ok=True)

# Keep JIT artifacts off home quota-limited paths.
os.environ["TORCH_EXTENSIONS_DIR"] = TORCH_EXTENSIONS_DIR
os.environ["TRITON_CACHE_DIR"] = TRITON_CACHE_DIR

DS_CONFIG_PATH = os.path.join(BASE_DIR, "ds_config.json")
# ──────────────────────────────────────────────────────
# END: MODIFY THE PATH (Local output directories, ALLOWED TO MODIFY)
# ──────────────────────────────────────────────────────

# ──────────────────────────────────────────────────────
# START: HELPER FUNCTIONS AND CLASSES ( DO NOT MODIFY)
# ──────────────────────────────────────────────────────
def set_seed(seed):
    """Ensure deterministic initialization and sampling."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)
# ──────────────────────────────────────────────────────
# END: HELPER FUNCTIONS AND CLASSES ( DO NOT MODIFY)
# ──────────────────────────────────────────────────────

# Hyperparameters
block_size = 512


# ──────────────────────────────────────────────────────
# Step 3 - Distributed Training
# ──────────────────────────────────────────────────────
'''
## STEP 3: Distributed Training with DeepSpeed
----

### Objective
Train a GPT-2 mini model from scratch using DeepSpeed with a SLURM-based distributed initialization.

### Guidelines/Suggestions
1. Load the preprocessed training data (`final_train_dataset`) and initialize the model using `AutoModelForCausalLM.from_config`.
2. Initialize DeepSpeed at `DS_CONFIG_PATH`.
3. Write a training loop. Ensure you handle DeepSpeed's `backward()` and `step()`.
4. You may log metrics including VRAM utilization, GPU utilization, and Throughput (tokens/sec) periodically.
5. You may save DeepSpeed checkpoints periodically to ensure you have checkpointed models in case of terminated runs, and at the end of the epoch.
6. Export the final model in HuggingFace format using `save_pretrained`.

### DeepSpeed ZeRO Optimization Analysis (Mandatory)
----

#### Objective
Evaluate the impact of DeepSpeed ZeRO optimization stages on distributed training
performance, memory usage, and communication overhead.

#### Requirements
You MUST run training with the following ZeRO configurations:
- ZeRO Stage 0 (baseline, no optimization)
- ZeRO Stage 1
- ZeRO Stage 2
- ZeRO Stage 3
You MAY explore other Parallelism Techniques (e.g. Pipeline Parallelism, etc.), if you want to.

You MAY record the following metrics:
1. Total Training Time
2. Compute Time (forward + backward pass)
3. Communication Time (gradient synchronization / parameter sharding overhead)
4. Throughput (tokens processed per second)
5. GPU Memory Utilization (VRAM usage)

#### Instrumentation Suggestions
- Use DeepSpeed logs and profiling tools wherever possible.
- You MAY additionally use:
    * torch.cuda.Event for compute timing
    * DeepSpeed engine logs for communication timing
    * nvidia-smi / NVML for GPU memory utilization
- Clearly document how each metric is measured and any approximations used in your report.

#### Report Minimum Requirements
Your report MUST include:

1. Comparison of all ZeRO stages across all collected metrics.
2. Detailed analysis addressing the following:
   - How does communication overhead change across ZeRO stages?
   - What are the trade-offs between memory savings and runtime?
   - At which ZeRO stage do diminishing returns or performance degradation appear?
   - Which ZeRO stage performs best for your setup, and why?

#### Notes
- Superficial or qualitative observations without supporting data may be penalized.
'''

#######################################
###!@3 START ANSWER STEP 3

def step_3_training():
    """
    Train GPT-2-mini model from scratch using DeepSpeed with SLURM-based distributed initialization.
    """

    # ── Output directories ──
    now_dt = datetime.datetime.now()
    date_str = now_dt.strftime("%Y-%m-%d")
    time_str = now_dt.strftime("%H-%M-%S")
    checkpoint_dir = os.path.join(BASE_DIR, "checkpoints", date_str, time_str)
    hf_output_dir  = os.path.join(BASE_DIR, "gpt2_trained", date_str, time_str)

    ## start your edits here  =================
    # -------------------------------------------------------------------------
    # Reliability/scaling strategy for Step 3 (high-level):
    # 1) Run all required ZeRO stages in one script for apples-to-apples metrics.
    # 2) Make training restartable by scanning and loading latest valid checkpoint.
    # 3) Protect progress with both step-based and time-based checkpoint triggers.
    # 4) Handle preemption signals by writing emergency checkpoints.
    # 5) Keep checkpoint storage bounded via retention pruning.
    # 6) Record globally aggregated metrics for reproducible reporting.
    # -------------------------------------------------------------------------

    # Distributed process metadata used for rank-aware setup/logging.
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    # Pin each process to one GPU (standard DDP/DeepSpeed multi-GPU pattern).
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    def _dist_barrier():
        # Avoid NCCL "unknown devices" warning by pinning barrier to local GPU.
        if torch.cuda.is_available():
            dist.barrier(device_ids=[local_rank])
        else:
            dist.barrier()

    # Optional resume root to reuse an existing checkpoint directory tree.
    # This allows explicit restart from a known run directory.
    resume_root = ""  # Hardcoded; set to checkpoint path string to force resume root.
    if resume_root:
        checkpoint_dir = os.path.abspath(resume_root)
        rel_path = os.path.relpath(checkpoint_dir, os.path.join(BASE_DIR, "checkpoints"))
        hf_output_dir = os.path.join(BASE_DIR, "gpt2_trained", rel_path)

    # Create output folders once on rank-0, then synchronize all ranks.
    if rank == 0:
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(hf_output_dir, exist_ok=True)
    _dist_barrier()

    # Load preprocessed dataset from disk. Handle either Dataset or DatasetDict.
    # Keeping this path local avoids writing to shared read-only storage.
    ds_obj = load_from_disk(final_train_dataset)
    if isinstance(ds_obj, DatasetDict):
        if "train" in ds_obj:
            train_dataset = ds_obj["train"]
        else:
            train_dataset = ds_obj[list(ds_obj.keys())[0]]
    else:
        train_dataset = ds_obj

    # Ensure tensors are returned directly from the dataloader for model inputs.
    # This avoids repeated Python-to-Tensor conversion overhead inside the loop.
    tensor_columns = [c for c in ["input_ids", "attention_mask", "labels"] if c in train_dataset.column_names]
    train_dataset.set_format(type="torch", columns=tensor_columns)

    # Runtime knobs (hardcoded in place).
    num_epochs = 1
    micro_batch_size = 32
    grad_accum_steps = 1
    learning_rate = 1e-4
    save_every = 1000
    save_every_minutes = 20.0
    max_steps = 1200
    num_workers = 8
    keep_last = 3
    milestone_every = 1000
    log_every = 50
    stage_time_limit_minutes = 45.0
    resume_enabled = True
    # Hardcoded slot budget controls for <4h jobs.
    total_slot_minutes = 235.0
    reserve_for_eval_minutes = 25.0
    safety_tail_minutes = 5.0
    # If >0, do expensive CUDA event/sync timing every N steps; 0 disables per-step sync overhead.
    profile_sync_every = 0

    # Total budget available for all ZeRO training stages in this run.
    training_budget_minutes = max(
        30.0,
        total_slot_minutes - reserve_for_eval_minutes - safety_tail_minutes,
    )

    def _now_iso():
        # UTC timestamp for checkpoint/client metadata and logs.
        return datetime.datetime.utcnow().isoformat() + "Z"

    # Shared mutable state for cooperative stop handling after SIGTERM/SIGINT.
    # We checkpoint and exit cleanly instead of dying mid-step.
    stop_state = {"stop_requested": False, "signal": None}

    def _signal_handler(signum, _frame):
        # Minimal work in signal handler: set intent and defer heavy ops to loop.
        stop_state["stop_requested"] = True
        stop_state["signal"] = int(signum)

    signal.signal(signal.SIGTERM, _signal_handler)
    signal.signal(signal.SIGINT, _signal_handler)

    def _step_from_tag(tag):
        # Parse numeric step suffix from tags like step_500 / final_step_1200.
        m = re.search(r"(\d+)$", tag)
        return int(m.group(1)) if m else -1

    def _list_checkpoint_tags(stage_dir):
        # Return candidate tags sorted newest-first by numeric step.
        # This ordering powers "latest-valid" resume fallback.
        if not os.path.exists(stage_dir):
            return []
        tags = []
        for name in os.listdir(stage_dir):
            path = os.path.join(stage_dir, name)
            if not os.path.isdir(path):
                continue
            if name.startswith("step_") or name.startswith("final_step_") or name.startswith("emergency_step_"):
                tags.append(( _step_from_tag(name), name))
        tags.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [name for _, name in tags]

    def _try_resume_latest(engine, stage_dir):
        # Attempt newest checkpoint first, but keep all ranks on the same tag.
        # Rank-0 discovers candidate tags; all ranks try each tag in lockstep.
        tags_obj = [_list_checkpoint_tags(stage_dir) if rank == 0 else None]
        dist.broadcast_object_list(tags_obj, src=0)
        candidate_tags = tags_obj[0] or []

        for tag in candidate_tags:
            load_ok_local = 1
            local_state = {}
            try:
                load_path, client_state = engine.load_checkpoint(stage_dir, tag=tag)
                if load_path is None:
                    load_ok_local = 0
                else:
                    local_state = (client_state or {})
            except Exception as e:
                load_ok_local = 0
                if rank == 0:
                    print(f"[resume] Failed to load {tag}, trying older checkpoint. Error: {e}")

            ok_tensor = torch.tensor([load_ok_local], dtype=torch.int64, device=device)
            dist.all_reduce(ok_tensor, op=dist.ReduceOp.MIN)
            all_loaded = int(ok_tensor.item()) == 1

            if all_loaded:
                # Use rank-0 client_state as canonical resume state for all ranks.
                state_obj = [local_state if rank == 0 else None]
                dist.broadcast_object_list(state_obj, src=0)
                return tag, (state_obj[0] or {})

            _dist_barrier()

        return None, {}

    def _prune_checkpoints(stage_dir):
        # Retention policy:
        # - Always keep final/emergency checkpoints
        # - Keep milestone checkpoints (e.g., every 1000 steps)
        # - Keep most recent K rolling checkpoints
        # - Delete older non-milestone rolling checkpoints
        if not os.path.exists(stage_dir):
            return

        keep = set()
        rolling = []
        for tag in _list_checkpoint_tags(stage_dir):
            step_num = _step_from_tag(tag)

            if tag.startswith("final_step_") or tag.startswith("emergency_step_"):
                keep.add(tag)
                continue

            if step_num >= 0 and milestone_every > 0 and step_num % milestone_every == 0:
                keep.add(tag)
                continue

            rolling.append((step_num, tag))

        rolling.sort(key=lambda x: x[0], reverse=True)
        for _, tag in rolling[:keep_last]:
            keep.add(tag)

        for _, tag in rolling[keep_last:]:
            if tag not in keep:
                shutil.rmtree(os.path.join(stage_dir, tag), ignore_errors=True)

    def _save_checkpoint_and_prune(engine, stage_dir, tag, client_state):
        # Save on each rank and reduce success flag globally.
        # Prune only if every rank saved successfully, preventing inconsistent state.
        saved_local = 1
        try:
            engine.save_checkpoint(stage_dir, tag=tag, client_state=client_state)
        except Exception as e:
            saved_local = 0
            print(f"[rank {rank}] Checkpoint save failed for tag={tag}: {e}")

        ok_tensor = torch.tensor([saved_local], dtype=torch.int64, device=device)
        dist.all_reduce(ok_tensor, op=dist.ReduceOp.MIN)
        all_saved = int(ok_tensor.item()) == 1

        _dist_barrier()
        if rank == 0 and all_saved:
            _prune_checkpoints(stage_dir)
        _dist_barrier()

        return all_saved

    # Mandatory ZeRO sweep for assignment analysis.
    # Each stage is trained as an isolated run to compare trade-offs fairly.
    zero_stages = [0,1,2,3]
    stage_summaries = []

    # Train a fresh model for each ZeRO stage to compare runtime/memory trade-offs.
    training_start_t = time.time()

    for stage_idx, zero_stage in enumerate(zero_stages):
        # Dynamic per-stage cap so earlier stages cannot starve later ones.
        elapsed_train_minutes = (time.time() - training_start_t) / 60.0
        remaining_train_minutes = max(8.0, training_budget_minutes - elapsed_train_minutes)
        remaining_stage_count = len(zero_stages) - stage_idx
        stage_time_limit_current = min(
            stage_time_limit_minutes,
            max(8.0, remaining_train_minutes / max(1, remaining_stage_count)),
        )

        if rank == 0:
            print(f"\n>>> Starting training for ZeRO Stage {zero_stage}")
            print(
                f"[ZeRO-{zero_stage}] budget: stage_cap_min={stage_time_limit_current:.1f}, "
                f"remaining_train_min={remaining_train_minutes:.1f}, "
                f"remaining_stages={remaining_stage_count}"
            )

        # Stage-specific checkpoint directory.
        # Separation prevents collisions between stage tags.
        stage_dir = os.path.join(checkpoint_dir, f"zero_stage_{zero_stage}")
        if rank == 0:
            os.makedirs(stage_dir, exist_ok=True)
        _dist_barrier()

        # Distributed sampler shards the training set across ranks.
        # All ranks see disjoint slices per epoch for scalable data parallelism.
        sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=True,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=micro_batch_size,
            sampler=sampler,
            collate_fn=default_data_collator,
            drop_last=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=(num_workers > 0),
        )

        # Reinitialize model from config for fair, stage-wise comparisons.
        # This avoids warm-start bias across ZeRO stage experiments.
        model_config = AutoConfig.from_pretrained(GPT2_CONFIG_DIR)
        model = AutoModelForCausalLM.from_config(model_config)

        # Build DeepSpeed config dynamically and persist to DS_CONFIG_PATH.
        # This keeps all launch-time knobs explicit and logged.
        ds_config = {
            "train_micro_batch_size_per_gpu": micro_batch_size,
            "gradient_accumulation_steps": grad_accum_steps,
            "train_batch_size": micro_batch_size * grad_accum_steps * world_size,
            "optimizer": {
                "type": "AdamW",
                "params": {
                    "lr": learning_rate,
                    "betas": [0.9, 0.95],
                    "eps": 1e-8,
                    "weight_decay": 0.1,
                    "torch_adam": True,
                },
            },
            "fp16": {"enabled": torch.cuda.is_available()},
            "zero_optimization": {"stage": zero_stage},
            "zero_allow_untested_optimizer": True,
            "gradient_clipping": 1.0,
            "steps_per_print": 100,
            "wall_clock_breakdown": False,
        }

        if zero_stage > 0:
            # Common ZeRO comm/memory optimizations for sharded stages.
            ds_config["zero_optimization"].update(
                {
                    "allgather_partitions": True,
                    "reduce_scatter": True,
                    "overlap_comm": True,
                    "contiguous_gradients": True,
                }
            )
        if zero_stage == 3:
            # Needed for reliable consolidated model save with ZeRO-3 partitioning.
            ds_config["zero_optimization"]["stage3_gather_16bit_weights_on_model_save"] = True
            # Socket-only NCCL can be fragile with overlapped/sharded collectives on some clusters.
            # Use conservative ZeRO-3 comm settings to prevent rank desynchronization.
            ds_config["zero_optimization"].update(
                {
                    "allgather_partitions": False,
                    "reduce_scatter": False,
                    "overlap_comm": False,
                    "contiguous_gradients": True,
                }
            )

        # Validate all ranks are using exactly the same DS config before initialize.
        cfg_hash_local = hashlib.sha1(json.dumps(ds_config, sort_keys=True).encode("utf-8")).hexdigest()
        cfg_hashes = [None for _ in range(world_size)]
        dist.all_gather_object(cfg_hashes, cfg_hash_local)
        if len(set(cfg_hashes)) != 1:
            raise RuntimeError(f"DeepSpeed config mismatch across ranks: {cfg_hashes}")

        if rank == 0:
            with open(DS_CONFIG_PATH, "w", encoding="utf-8") as f:
                json.dump(ds_config, f, indent=2)
        _dist_barrier()

        engine, _, _, _ = deepspeed.initialize(
            model=model,
            model_parameters=model.parameters(),
            config=ds_config,
        )
        engine.train()

        # Resume state is loaded from checkpoint client_state (if available).
        resumed_from_tag = None
        resume_state = {}
        if resume_enabled:
            resumed_from_tag, resume_state = _try_resume_latest(engine, stage_dir)
            if rank == 0 and resumed_from_tag is not None:
                print(f"[ZeRO-{zero_stage}] Resumed from checkpoint tag: {resumed_from_tag}")

        # Resume counters default to zero for fresh runs.
        global_step = int(resume_state.get("global_step", 0))
        start_epoch = int(resume_state.get("epoch", 0))

        local_loss_sum = 0.0
        local_loss_count = 0.0
        local_tokens = 0.0
        local_compute_ms = 0.0
        local_comm_ms = 0.0

        if torch.cuda.is_available():
            # Reset so per-stage memory peak reflects only this stage.
            torch.cuda.reset_peak_memory_stats(device)

        stage_t0 = time.time()
        last_save_time = time.time()
        last_heartbeat_t = stage_t0

        # interrupted=True means we received a termination signal and should
        # emit emergency checkpoint before ending stage loop.
        interrupted = False
        time_capped = False
        for epoch in range(start_epoch, num_epochs):
            sampler.set_epoch(epoch)

            for batch in train_loader:
                # Stop promptly but gracefully when signal is raised.
                if stop_state["stop_requested"]:
                    interrupted = True
                    break

                if stage_time_limit_current > 0 and (time.time() - stage_t0) >= (stage_time_limit_current * 60.0):
                    time_capped = True
                    if rank == 0:
                        print(f"[ZeRO-{zero_stage}] Stage time limit reached at step={global_step}; moving to next stage.")
                    break

                step_t0 = time.time()

                # Move batch tensors to engine device with async copy where possible.
                batch = {k: v.to(engine.device, non_blocking=True) for k, v in batch.items()}
                if "attention_mask" not in batch and "input_ids" in batch:
                    # Avoid masked-attention warning and make intent explicit for fixed-length batches.
                    batch["attention_mask"] = torch.ones_like(batch["input_ids"])
                if "labels" not in batch and "input_ids" in batch:
                    # Causal LM target defaults to next-token prediction on input_ids.
                    batch["labels"] = batch["input_ids"].clone()

                # Optional fine-grained profiling. Disabled by default to avoid sync slowdown.
                should_profile_step = (
                    torch.cuda.is_available()
                    and profile_sync_every > 0
                    and ((global_step + 1) % profile_sync_every == 0)
                )

                if should_profile_step:
                    compute_start = torch.cuda.Event(enable_timing=True)
                    compute_end = torch.cuda.Event(enable_timing=True)
                    compute_start.record()

                # Standard DeepSpeed step: forward -> backward -> optimizer step.
                outputs = engine(**batch)
                loss = outputs.loss
                engine.backward(loss)
                engine.step()
                current_loss = float(loss.detach().float().item())

                if should_profile_step:
                    compute_end.record()
                    torch.cuda.synchronize(device)
                    step_compute_ms = compute_start.elapsed_time(compute_end)
                elif not torch.cuda.is_available():
                    step_compute_ms = (time.time() - step_t0) * 1000.0
                else:
                    step_compute_ms = 0.0

                # Communication/overhead approximation from total minus compute.
                step_total_ms = (time.time() - step_t0) * 1000.0
                step_comm_ms = max(step_total_ms - step_compute_ms, 0.0) if should_profile_step else 0.0

                tokens_this_step = 0
                if "input_ids" in batch:
                    tokens_this_step = int(batch["input_ids"].numel())

                local_loss_sum += current_loss
                local_loss_count += 1.0
                local_tokens += float(tokens_this_step)
                local_compute_ms += float(step_compute_ms)
                local_comm_ms += float(step_comm_ms)

                global_step += 1

                if rank == 0 and global_step % log_every == 0:
                    elapsed_s = max(time.time() - stage_t0, 1e-6)
                    throughput = (local_tokens * world_size) / elapsed_s
                    avg_loss_local = local_loss_sum / max(local_loss_count, 1.0)
                    print(
                        f"[ZeRO-{zero_stage}] step={global_step} "
                        f"loss_step={current_loss:.4f} "
                        f"loss_avg_running={avg_loss_local:.4f} "
                        f"throughput_tokens_per_s={throughput:.2f}"
                    )

                if rank == 0 and (time.time() - last_heartbeat_t) >= 300.0:
                    elapsed_s = time.time() - stage_t0
                    print(
                        f"[ZeRO-{zero_stage}] heartbeat step={global_step} "
                        f"elapsed_s={elapsed_s:.1f} last_loss={current_loss:.4f}"
                    )
                    last_heartbeat_t = time.time()

                # Persist minimal resumable state with each save.
                client_state = {
                    "global_step": global_step,
                    "epoch": epoch,
                    "saved_at": _now_iso(),
                    "zero_stage": zero_stage,
                }

                # Step-based checkpoint trigger (rank-0 decides, all ranks execute).
                step_ckpt_obj = [
                    (f"step_{global_step}" if (rank == 0 and save_every > 0 and global_step % save_every == 0) else None)
                ]
                dist.broadcast_object_list(step_ckpt_obj, src=0)
                step_ckpt_tag = step_ckpt_obj[0]
                if step_ckpt_tag is not None:
                    _save_checkpoint_and_prune(
                        engine,
                        stage_dir,
                        tag=step_ckpt_tag,
                        client_state=client_state,
                    )
                    save_time_obj = [time.time() if rank == 0 else None]
                    dist.broadcast_object_list(save_time_obj, src=0)
                    last_save_time = float(save_time_obj[0])

                # Time-based checkpoint trigger (rank-0 wall-clock governs trigger).
                # Limits worst-case progress loss when steps are slow or variable.
                time_ckpt_obj = [None]
                if rank == 0 and save_every_minutes > 0 and (time.time() - last_save_time) >= (save_every_minutes * 60.0):
                    time_ckpt_obj[0] = f"step_{global_step}"
                dist.broadcast_object_list(time_ckpt_obj, src=0)
                time_ckpt_tag = time_ckpt_obj[0]
                if time_ckpt_tag is not None:
                    _save_checkpoint_and_prune(
                        engine,
                        stage_dir,
                        tag=time_ckpt_tag,
                        client_state=client_state,
                    )
                    save_time_obj = [time.time() if rank == 0 else None]
                    dist.broadcast_object_list(save_time_obj, src=0)
                    last_save_time = float(save_time_obj[0])

                if max_steps > 0 and global_step >= max_steps:
                    break

            if interrupted or time_capped or (max_steps > 0 and global_step >= max_steps):
                break

        if interrupted:
            # Emergency save on signal-driven early exit for preemption resilience.
            emergency_tag = f"emergency_step_{global_step}"
            emergency_state = {
                "global_step": global_step,
                "epoch": epoch if 'epoch' in locals() else 0,
                "saved_at": _now_iso(),
                "zero_stage": zero_stage,
                "signal": stop_state["signal"],
            }
            _save_checkpoint_and_prune(engine, stage_dir, tag=emergency_tag, client_state=emergency_state)
            if rank == 0:
                print(f"[ZeRO-{zero_stage}] Emergency checkpoint saved: {emergency_tag}")
        else:
            final_state = {
                "global_step": global_step,
                "epoch": num_epochs,
                "saved_at": _now_iso(),
                "zero_stage": zero_stage,
            }
            _save_checkpoint_and_prune(
                engine,
                stage_dir,
                tag=f"final_step_{global_step}",
                client_state=final_state,
            )

        stage_total_s_local = time.time() - stage_t0

        # Aggregate all key counters across ranks for global metrics.
        metrics_tensor = torch.tensor(
            [local_tokens, local_compute_ms, local_comm_ms, local_loss_sum, local_loss_count],
            dtype=torch.float64,
            device=device,
        )
        dist.all_reduce(metrics_tensor, op=dist.ReduceOp.SUM)

        # Stage wall-time is reported as max rank time (slowest rank dominates).
        stage_time_tensor = torch.tensor([stage_total_s_local], dtype=torch.float64, device=device)
        dist.all_reduce(stage_time_tensor, op=dist.ReduceOp.MAX)

        peak_mem_gb_local = 0.0
        if torch.cuda.is_available():
            peak_mem_gb_local = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        peak_mem_tensor = torch.tensor([peak_mem_gb_local], dtype=torch.float64, device=device)
        dist.all_reduce(peak_mem_tensor, op=dist.ReduceOp.MAX)

        total_tokens_global = float(metrics_tensor[0].item())
        total_compute_ms_global = float(metrics_tensor[1].item())
        total_comm_ms_global = float(metrics_tensor[2].item())
        total_loss_sum_global = float(metrics_tensor[3].item())
        total_loss_count_global = float(metrics_tensor[4].item())
        stage_total_s = float(stage_time_tensor[0].item())

        throughput_global = total_tokens_global / max(stage_total_s, 1e-6)
        avg_loss_global = total_loss_sum_global / max(total_loss_count_global, 1.0)

        summary = {
            "zero_stage": zero_stage,
            "global_steps": global_step,
            "resumed_from": resumed_from_tag,
            "avg_train_loss_global": avg_loss_global,
            "total_training_time_s": stage_total_s,
            "compute_time_s_approx": total_compute_ms_global / 1000.0,
            "communication_time_s_approx": total_comm_ms_global / 1000.0,
            "throughput_tokens_per_s": throughput_global,
            "peak_gpu_memory_gb_max_rank": float(peak_mem_tensor[0].item()),
            "measurement_notes": {
                "wall_time": "max across ranks for stage wall-clock duration",
                "compute_time": "sum of per-rank CUDA event timings over train steps",
                "communication_time": "total_step_time - compute_time approximation",
            },
            "time_capped": time_capped,
            "stage_config_snapshot": {
                "num_epochs": num_epochs,
                "micro_batch_size": micro_batch_size,
                "grad_accum_steps": grad_accum_steps,
                "learning_rate": learning_rate,
                "save_every_steps": save_every,
                "save_every_minutes": save_every_minutes,
                "keep_last": keep_last,
                "milestone_every": milestone_every,
                "stage_time_limit_minutes": stage_time_limit_current,
                "training_budget_minutes": training_budget_minutes,
            },
        }

        if rank == 0:
            # Rank-0 writes consolidated metrics for downstream report generation.
            stage_summaries.append(summary)
            print(f"[ZeRO-{zero_stage}] summary: {json.dumps(summary, indent=2)}")

        if zero_stage == 3 and rank == 0:
            # Export final model in HF format from ZeRO-3 stage for evaluation/inference.
            final_stage_hf_dir = os.path.join(hf_output_dir, "zero_stage_3")
            os.makedirs(final_stage_hf_dir, exist_ok=True)

            saved_ok = False
            try:
                saved_ok = bool(engine.save_16bit_model(final_stage_hf_dir, "pytorch_model.bin"))
            except Exception:
                saved_ok = False

            if not saved_ok:
                engine.module.save_pretrained(final_stage_hf_dir)
            else:
                engine.module.config.save_pretrained(final_stage_hf_dir)

            try:
                tokenizer = AutoTokenizer.from_pretrained(GPT2_CONFIG_DIR, use_fast=True)
                tokenizer.save_pretrained(final_stage_hf_dir)
            except Exception as e:
                print(f"Tokenizer save skipped: {e}")

        # Proactively release stage-specific GPU memory before next stage starts.
        del engine
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        _dist_barrier()

        if interrupted:
            break

    if rank == 0:
        # Final stage-wise metrics artifact for assignment analysis.
        metrics_path = os.path.join(checkpoint_dir, "zero_stage_metrics.json")
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(stage_summaries, f, indent=2)
        print(f"Saved ZeRO stage metrics to {metrics_path}")


    ## end your edits here  =================

    return checkpoint_dir

###!@3 END ANSWER STEP 3
    

# ──────────────────────────────────────────────
# Step 4 - Evaluation
# ──────────────────────────────────────────────
'''
## STEP 4: Model and Checkpoint Evaluation
----

### Objective
Evaluate the trained model and multiple checkpoints to track progress and quality.

### Guidelines
1. Identify the saved checkpoints in `checkpoint_dir` and select a subset to evaluate.
2. For each selected checkpoint:
   - Calculate Perplexity on the test dataset using a sliding window approach with `stride=512`.
   - Generate a short text sample (e.g., 50 new tokens) to qualitatively assess the model using a dummy prompt.
3. Partition checkpoints across ranks to speed up evaluation.
4. Aggregate results from all ranks and save them to a JSON file (`perplexity_results.json`) in the `checkpoint_dir`.
    Format : 
    [{
        "checkpoint": "step_1000",
        "perplexity": 10.0,
        "sample":{
            "prompt": "Once upon a time",
            "response": "Hello, my name is ..."
        }
    },
    ...]
'''

#######################################
###!@4 START ANSWER STEP 4

def step_4_evaluation(checkpoint_dir):
    """
    Evaluate perplexity and generate samples for multiple checkpoints.
    """
    print(f">>> Starting Step 4: Evaluation on {checkpoint_dir}...")
    
    ## start your edits here  =================
    # -------------------------------------------------------------------------
    # Reliability/scaling strategy for Step 4 (high-level):
    # 1) Discover checkpoint candidates and optionally cap evaluation count.
    # 2) Load existing partial/final results and skip already done checkpoints.
    # 3) Partition pending checkpoints across ranks for parallel evaluation.
    # 4) Persist partial results atomically after each distributed round.
    # 5) Emit final sorted JSON once all ranks finish.
    # -------------------------------------------------------------------------

    # Rank metadata for distributed evaluation.
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    def _dist_barrier():
        if torch.cuda.is_available():
            dist.barrier(device_ids=[local_rank])
        else:
            dist.barrier()

    try:
        # Prefer assignment-provided tokenizer for consistency with training artifacts.
        tokenizer = AutoTokenizer.from_pretrained(GPT2_CONFIG_DIR, use_fast=True)
    except Exception:
        # Fallback keeps evaluation robust even if local tokenizer artifacts are absent.
        tokenizer = AutoTokenizer.from_pretrained("gpt2", use_fast=True)

    if tokenizer.pad_token is None:
        # Generation APIs often require pad token; EOS is a safe default for GPT-2.
        tokenizer.pad_token = tokenizer.eos_token

    def _now_iso():
        # Timestamp used in per-checkpoint evaluation records.
        return datetime.datetime.utcnow().isoformat() + "Z"

    def _save_json_atomic(path, payload):
        # Atomic write prevents truncated/half-written result files on interruption.
        tmp_path = path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, path)

    def _load_existing_results(path):
        # Graceful loader for resume mode: treat malformed files as empty progress.
        if not os.path.exists(path):
            return []
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, list) else []
        except Exception:
            return []

    # Load test data from shared path, supporting both Dataset and DatasetDict.
    test_obj = load_from_disk(final_test_dataset)
    if isinstance(test_obj, DatasetDict):
        if "test" in test_obj:
            test_dataset = test_obj["test"]
        else:
            test_dataset = test_obj[list(test_obj.keys())[0]]
    else:
        test_dataset = test_obj

    # Optional token cap for faster/safer evaluation on very large test corpora.
    max_eval_tokens = -1
    all_test_ids = []
    if "input_ids" in test_dataset.column_names:
        # Fast path when tokenized ids already exist.
        for ex in test_dataset:
            ids = ex["input_ids"]
            if isinstance(ids, torch.Tensor):
                ids = ids.tolist()
            all_test_ids.extend(ids)
            if max_eval_tokens > 0 and len(all_test_ids) >= max_eval_tokens:
                all_test_ids = all_test_ids[:max_eval_tokens]
                break
    elif "text" in test_dataset.column_names:
        # Fallback tokenization path for raw-text test datasets.
        for txt in test_dataset["text"]:
            all_test_ids.extend(tokenizer(txt, add_special_tokens=False)["input_ids"])
            if max_eval_tokens > 0 and len(all_test_ids) >= max_eval_tokens:
                all_test_ids = all_test_ids[:max_eval_tokens]
                break
    else:
        raise ValueError("Test dataset must contain either 'input_ids' or 'text' column for evaluation.")

    if len(all_test_ids) < 2:
        raise ValueError("Test dataset is too small for perplexity evaluation.")

    # Discover both HF-style and DeepSpeed-style checkpoints recursively.
    checkpoint_candidates = []
    for root, dirs, files in os.walk(checkpoint_dir):
        if "config.json" in files and (
            "model.safetensors" in files
            or "pytorch_model.bin" in files
            or any(f.startswith("pytorch_model-") for f in files)
        ):
            checkpoint_candidates.append(root)
            continue

        for d in dirs:
            if d.startswith("step_") or d.startswith("final_step_") or d.startswith("emergency_step_"):
                checkpoint_candidates.append(os.path.join(root, d))

    # Deduplicate + sort for deterministic processing order.
    checkpoint_candidates = sorted(list(set(checkpoint_candidates)))

    max_eval_ckpts = 8
    if max_eval_ckpts > 0 and len(checkpoint_candidates) > max_eval_ckpts:
        idxs = np.linspace(0, len(checkpoint_candidates) - 1, num=max_eval_ckpts, dtype=int).tolist()
        checkpoint_candidates = [checkpoint_candidates[i] for i in idxs]

    partial_results_path = os.path.join(checkpoint_dir, "perplexity_results.partial.json")
    final_results_path = os.path.join(checkpoint_dir, "perplexity_results.json")

    # Merge prior partial and final results to support resumable evaluation.
    existing_by_ckpt = {}
    if rank == 0:
        for item in _load_existing_results(partial_results_path):
            if isinstance(item, dict) and "checkpoint" in item:
                existing_by_ckpt[item["checkpoint"]] = item
        for item in _load_existing_results(final_results_path):
            if isinstance(item, dict) and "checkpoint" in item:
                existing_by_ckpt[item["checkpoint"]] = item

    # Broadcast completed checkpoint set from rank-0 to all ranks.
    done_ckpts_obj = [sorted(existing_by_ckpt.keys()) if rank == 0 else None]
    dist.broadcast_object_list(done_ckpts_obj, src=0)
    done_ckpts = set(done_ckpts_obj[0] or [])

    remaining_candidates = [
        p for p in checkpoint_candidates
        if os.path.relpath(p, checkpoint_dir) not in done_ckpts
    ]

    if rank == 0:
        print(
            f"Found {len(checkpoint_candidates)} checkpoint candidates, "
            f"{len(done_ckpts)} already done, {len(remaining_candidates)} remaining"
        )

    # Round-robin sharding of checkpoints across ranks for balanced parallelism.
    local_candidates = [p for i, p in enumerate(remaining_candidates) if i % world_size == rank]

    def _load_model_from_candidate(path):
        # Strategy 1: direct HF model load (works for exported checkpoints).
        try:
            mdl = AutoModelForCausalLM.from_pretrained(path)
            mdl.to(device)
            mdl.eval()
            return mdl, None
        except Exception:
            pass

        # Strategy 2: recover from DeepSpeed tag directory.
        tag = os.path.basename(path)
        stage_dir = os.path.dirname(path)

        detected_stage = 0
        for part in path.split(os.sep):
            if part.startswith("zero_stage_"):
                try:
                    detected_stage = int(part.split("zero_stage_")[1])
                except Exception:
                    detected_stage = 0
                break

        # Rebuild model skeleton from config, then hydrate weights from DS checkpoint.
        model_config = AutoConfig.from_pretrained(GPT2_CONFIG_DIR)
        mdl = AutoModelForCausalLM.from_config(model_config)
        engine, _, _, _ = deepspeed.initialize(
            model=mdl,
            model_parameters=mdl.parameters(),
            config={
                "train_micro_batch_size_per_gpu": 1,
                "gradient_accumulation_steps": 1,
                "optimizer": {"type": "AdamW", "params": {"lr": 1e-4, "torch_adam": True}},
                "zero_optimization": {"stage": detected_stage},
                "zero_allow_untested_optimizer": True,
                "fp16": {"enabled": False},
            },
        )
        load_path, _ = engine.load_checkpoint(stage_dir, tag=tag, load_module_only=True)
        if load_path is not None:
            loaded_model = engine.module
            loaded_model.to(device)
            loaded_model.eval()
            return loaded_model, engine

        raise RuntimeError(f"Unable to load checkpoint at {path}")

    def _compute_perplexity_sliding_window(model, token_ids, stride=512):
        # Standard strided perplexity:
        # - evaluate long sequence with overlapping context windows
        # - mask overlap targets so only newly advanced tokens contribute
        max_len = getattr(model.config, "n_positions", 1024)
        seq_len = len(token_ids)

        nll_sum = 0.0
        token_count = 0
        prev_end = 0

        for begin_loc in range(0, seq_len, stride):
            end_loc = min(begin_loc + max_len, seq_len)
            trg_len = end_loc - prev_end

            # Build only the current window tensor to avoid giant contiguous allocations.
            input_slice = torch.tensor(token_ids[begin_loc:end_loc], dtype=torch.long, device=device).unsqueeze(0)
            target_slice = input_slice.clone()
            if trg_len < input_slice.size(1):
                target_slice[:, :-trg_len] = -100

            with torch.inference_mode():
                outputs = model(input_slice, labels=target_slice)
                neg_log_likelihood = outputs.loss * trg_len

            nll_sum += float(neg_log_likelihood.item())
            token_count += int(trg_len)
            prev_end = end_loc

            if end_loc == seq_len:
                break

        # Perplexity = exp(mean negative log-likelihood).
        ppl = math.exp(nll_sum / max(token_count, 1))
        return float(ppl)

    def _generate_sample(model):
        # Lightweight qualitative check for checkpoint outputs.
        prompt = "Once upon a time"
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=50,
                do_sample=True,
                top_k=50,
                top_p=0.95,
                temperature=0.8,
                pad_token_id=tokenizer.eos_token_id,
            )
        text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return {"prompt": prompt, "response": text}

    # Determine synchronized number of rounds so all_gather_object calls align across ranks.
    max_len_tensor = torch.tensor([len(local_candidates)], dtype=torch.int64, device=device)
    dist.all_reduce(max_len_tensor, op=dist.ReduceOp.MAX)
    max_rounds = int(max_len_tensor.item())

    # Each round: each rank may contribute one result; rank-0 atomically updates partial file.
    for i in range(max_rounds):
        local_result = None
        if i < len(local_candidates):
            ckpt_path = local_candidates[i]
            ckpt_name = os.path.relpath(ckpt_path, checkpoint_dir)
            engine_ref = None
            try:
                model, engine_ref = _load_model_from_candidate(ckpt_path)
                perplexity = _compute_perplexity_sliding_window(model, all_test_ids, stride=512)
                sample = _generate_sample(model)
                local_result = {
                    "checkpoint": ckpt_name,
                    "status": "completed",
                    "timestamp_utc": _now_iso(),
                    "perplexity": perplexity,
                    "sample": sample,
                }
            except Exception as e:
                local_result = {
                    "checkpoint": ckpt_name,
                    "status": "failed",
                    "timestamp_utc": _now_iso(),
                    "perplexity": None,
                    "sample": {
                        "prompt": "Once upon a time",
                        "response": f"Evaluation skipped due to error: {str(e)}",
                    },
                }
            finally:
                # Explicit cleanup to keep evaluation memory stable across many checkpoints.
                if 'model' in locals():
                    del model
                if engine_ref is not None:
                    del engine_ref
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, local_result)

        if rank == 0:
            for item in gathered:
                if isinstance(item, dict) and "checkpoint" in item:
                    existing_by_ckpt[item["checkpoint"]] = item

            # Persist incremental progress so restart can skip completed checkpoints.
            merged_partial = sorted(existing_by_ckpt.values(), key=lambda x: x["checkpoint"])
            _save_json_atomic(partial_results_path, merged_partial)

    if rank == 0:
        # Final deterministic result artifact.
        merged_final = sorted(existing_by_ckpt.values(), key=lambda x: x["checkpoint"])
        _save_json_atomic(final_results_path, merged_final)
        print(f"Saved evaluation results to {final_results_path}")

    _dist_barrier()


    ## end your edits here  =================

    return 

###!@4 END ANSWER STEP 4
    

# ─────────────────────────────────────────────────────────────────
# START: Main pipeline (Distributed Training & Eval) (DO NOT MODIFY)
# ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # ──────────────────────────────────────────────────────
    # START: SLURM ENVIRONMENT VARIABLES (DO NOT MODIFY)
    # ──────────────────────────────────────────────────────
    os.environ["RANK"] = os.environ["SLURM_PROCID"]
    os.environ["WORLD_SIZE"] = os.environ["SLURM_NTASKS"]
    os.environ["LOCAL_RANK"] = os.environ["SLURM_LOCALID"]

    master = subprocess.getoutput(
        "scontrol show hostnames $SLURM_NODELIST | head -n 1"
    )
    print("MASTER_ADDR:", master)
    os.environ["MASTER_ADDR"] = master
    os.environ.setdefault("MASTER_PORT", "29500")

    dist.init_process_group(backend="nccl")
    print(f"INIT DONE: {socket.gethostname()} rank {dist.get_rank()}")
    # ──────────────────────────────────────────────────────
    # END: SLURM ENVIRONMENT VARIABLES (DO NOT MODIFY)
    # ──────────────────────────────────────────────────────

    t_start = time.time()
    print(">>> Starting ML Assignment 2 Pipeline (Part 2)...")

    # Verify that dataset exists
    if not os.path.exists(final_train_dataset):
        raise FileNotFoundError(f"Missing fully preprocessed dataset at {final_train_dataset}. Did you run the Prep script first?")

    # Step 3: Train GPT-2-Small
    checkpoint_dir = step_3_training()

    # Step 4: Evaluate model and checkpoints
    if checkpoint_dir and os.path.exists(checkpoint_dir):
        step_4_evaluation(checkpoint_dir)

    print(f"Part 2 Complete! Execution Time (this rank): {time.time() - t_start:.2f}s")


    dist.destroy_process_group()
    print(f"DESTROY DONE: {socket.gethostname()} rank {dist.get_rank()}")

    
# ─────────────────────────────────────────────────────────────────
# END: Main pipeline (Distributed Training & Eval) (DO NOT MODIFY)
# ─────────────────────────────────────────────────────────────────


# ──────────────────────────────────────────────────────
# GUIDELINES TO RUN THE CODE
# ──────────────────────────────────────────────────────
'''
SLURM & DeepSpeed Execution Details:
The cluster is configured to run distributed PyTorch jobs via SLURM. 

1. Run the `/apps/myslot.sh` script to find out when your next slot is. Run command: `/apps/myslot.sh`
Example Outputs:

✅ Your slot is ACTIVE now!
   Reservation: team12_20260403_0345

   Run your job with:
   srun -N <num_gpus> --ntasks=<num_gpus> --partition=ds256 --qos=ds256_qos --reservation=team12_20260403_0345 -t <HH:MM:SS> /apps/run_wrapper.sh <your_script.py>

2. In case your slot is not active, you will get the following output. Please wait for your slot to be active.
⏳ Your slot is NOT active yet.
   Next reservation: team03_20260404_1145
   Starts at:        2026-04-04T11:45:00

3. If your slot is active, note down the reservation name.
4. Run the following command to run your script. Replace <your_reservation_name> with the reservation name you noted down. 
   Replace <time> with the time you want to run your script for. Yoor job won't launch if the time exceeds your slot.
   The job will automatically terminate if the time exceeds your slot. All slots are 4 hours long.
   Do not change the partition and qos.
   You can run the job for a maximum of 4 hours.
   Replace <your_script.py> with the path to your script.
   This script should be run in a distributed mode since it performs distributed training and evaluation.
   Example Command:

    srun -N <num_gpus> \
        --ntasks=<num_gpus>\
        --partition=ds256 \
        --qos=ds256_qos \
        --reservation=<your_reservation_name> \
        -t <time> \
        /apps/run_wrapper.sh <your_script.py>
'''