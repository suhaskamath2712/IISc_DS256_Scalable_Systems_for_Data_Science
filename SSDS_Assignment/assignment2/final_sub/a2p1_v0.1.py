# Run command:
# srun -N 1 --ntasks=1 --partition=ds256 --qos=ds256_qos --reservation=team09_20260404_1200 -t 03:20:00 /apps/run_wrapper.sh /scratch/suhaskamath/a2p1_v0.1.py

'''
## DS256 - Scalable Systems for Data Science | Jan 2026
# Assignment 2: LLM Distributed Training with DeepSpeed
# Part 1: Data Preprocessing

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

### Submission Guidelines (Part 1)
----
1. Run this script strictly on a **single node** as it handles CPU-bound tokenization. Launch configuration provided at the end of the script.
2. After implementing the steps, verify that the output passes the validation check.
3. Your final data will be saved to your `BASE_DIR`.

### Pipeline Steps (Part 1)
| Step | Name | Description |
|-------|------|-------------|
| 1 | Tokenization | Convert raw dataset text to tokenized format using GPT-2 Tokenizer|
| 2 | Preprocessing | Group tokenized sequences into blocks|
'''


# ─────────────────────────────────────────────
# START: DO NOT MODIFY THIS SECTION (IMPORT STATEMENTS, SHARED DIR, DATASET, MODEL)
# ─────────────────────────────────────────────
import os
import time
import multiprocessing
import numpy as np
import torch
from torch.utils.data import DataLoader
from datasets import load_dataset, load_from_disk
from transformers import AutoTokenizer, default_data_collator
import random

# Shared read-only directory containing the dataset
shared_dir = "/mnt/data/ds256_2026/as2" 
deduplicated_train_dataset_path = os.path.join(shared_dir, "train_dataset")
deduplicated_test_dataset_path = os.path.join(shared_dir, "test_dataset")
GPT2_TOKENIZER_DIR = os.path.join(shared_dir, "gpt2_tokenizer") 

# ──────────────────────────────────────────────────────
# END: DO NOT MODIFY THIS SECTION (IMPORT STATEMENTS, SHARED DIR, DATASET, MODEL)
# ──────────────────────────────────────────────────────

# ──────────────────────────────────────────────────────
# START: OTHER IMPORT STATEMENTS (ALLOWED TO MODIFY)
# ──────────────────────────────────────────────────────

# Add your import statements here
import json
import math
import datetime
import shutil
from datasets import Dataset, concatenate_datasets

# ──────────────────────────────────────────────────────
# END: OTHER IMPORT STATEMENTS (ALLOWED TO MODIFY)
# ──────────────────────────────────────────────────────

# ──────────────────────────────────────────────────────
# START: MODIFY THE BASE_DIR (Create these directories)
# ──────────────────────────────────────────────────────
# Local output directories (relative to working directory)
BASE_DIR = os.path.abspath("/scratch/suhaskamath/")

out_train_dataset = os.path.join(BASE_DIR, "train_dataset")
tokenized_train_dataset = os.path.join(out_train_dataset, "tokenized")
final_train_dataset = os.path.join(out_train_dataset, "final")
HF_CACHE_ROOT = os.path.join(BASE_DIR, ".hf_cache")
HF_DATASETS_CACHE_DIR = os.path.join(HF_CACHE_ROOT, "datasets")

os.makedirs(out_train_dataset, exist_ok=True)
os.makedirs(HF_DATASETS_CACHE_DIR, exist_ok=True)

# Keep Hugging Face cache on scratch to avoid home-directory quota failures.
os.environ["HF_HOME"] = HF_CACHE_ROOT
os.environ["HF_DATASETS_CACHE"] = HF_DATASETS_CACHE_DIR

def _is_loadable_dataset_dir(path):
    """True only when path is a valid Hugging Face saved Dataset/DatasetDict."""
    if not os.path.isdir(path):
        return False
    try:
        _ = load_from_disk(path)
        return True
    except Exception:
        return False

# Remove stale/empty artifact directories so main-step guards can trigger correctly.
for _artifact_dir in [tokenized_train_dataset, final_train_dataset]:
    if os.path.isdir(_artifact_dir) and not _is_loadable_dataset_dir(_artifact_dir):
        shutil.rmtree(_artifact_dir, ignore_errors=True)

# ──────────────────────────────────────────────────────
# END: MODIFY THE BASE_DIR (Create these directories)
# ──────────────────────────────────────────────────────

# Hyperparameters
block_size = 512

# ──────────────────────────────────────────────────────
# START: DO NOT MODIFY THIS SECTION (Schema helpers)
# ──────────────────────────────────────────────────────
STEP_1_SCHEMA = {
    'warc_id': 'string',
    'input_ids': 'array<int>'
}

def validate_schema(df, expected_columns):
    """Verifies that the dataframe contains the required columns with correct types."""
    import pandas as pd
    if isinstance(df, pd.DataFrame):
        df_cols = df.dtypes.to_dict()
        missing = [col for col in expected_columns if col not in df_cols]
        if missing:
            raise ValueError(f"Schema Validation Failed. Issues: {missing}")
        return

def validate_step_1(df):
    """Validate DataFrame schema for Step 1 (Tokenization)."""
    validate_schema(df, STEP_1_SCHEMA)
    print("STEP 1: Tokenization schema validation passed!")

def validate_step_2(train_data):
    """Validate DataLoader sanity for Step 2 (Preprocessing)."""
    print("Running DataLoader sanity check...")
    train_dataloader = DataLoader(
        train_data, shuffle=True, batch_size=1,
        collate_fn=default_data_collator
    )
    batch = next(iter(train_dataloader))
    print("Yielded input_ids shape:", batch["input_ids"].shape)
    
    assert batch["input_ids"].shape == (1, block_size), f"Expected shape (1, {block_size}), got {batch['input_ids'].shape}"
    print("STEP 2: Preprocessing (DataLoader sanity check) passed!")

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
# END: DO NOT MODIFY THIS SECTION (Schema helpers)
# ──────────────────────────────────────────────────────


# ──────────────────────────────────────────────────────
# Step 1 - Tokenization (ALLOWED TO MODIFY)
# ──────────────────────────────────────────────────────
'''
## STEP 1: Tokenization
----

### Objective
Tokenize text using the standard GPT-2 tokenizer from Hugging Face and save the resulting dataset.

### Guidelines
1. The train dataset is present in the shared directory `/mnt/data/ds256_2026/as2/train_dataset` (read only).
   The test dataset is present in the shared directory `/mnt/data/ds256_2026/as2/test_dataset` (read only).
   The files are in the parquet format. The files are the deduplicated dataset (pre tokenization). Feel free to explore the dataset before implementing the tokenization.
2. Load the parquet train dataset from `deduplicated_train_dataset_path` and the test dataset from `deduplicated_test_dataset_path`.
3. Run the GPT-2 tokenizer over the text data.
4. Save the tokenized dataset to `tokenized_train_dataset` and the test dataset to `tokenized_test_dataset`.

### Hint
* Check the handling of the `eos_token`.
* The tokenizer is already loaded in the `tokenizer` variable. Do not change the tokenizer.
'''

#######################################
###!@1 START ANSWER STEP 1

def step_1_tokenization():
    """
    Tokenize text using GPT-2 tokenizer from Hugging Face.
    """

    ## DO NOT MODIFY ##
    tokenizer = AutoTokenizer.from_pretrained(GPT2_TOKENIZER_DIR)
    print(tokenizer)
    ## DO NOT MODIFY ##

    ## start your edits here  =================
    # Default shard-size hint for local reasoning; effective value comes from env below.
    # Keeping work shard-based makes retries cheaper and limits peak memory pressure.
    A2_STEP1_SHARD_SIZE = 50000  # Adjust this based on memory constraints and dataset size.
    # Ensure EOS token handling is defined for GPT-2 style causal LM training.
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer must define an eos_token_id for Step 1 tokenization.")

    # Local output location for tokenized test split.
    out_test_dataset = os.path.join(BASE_DIR, "test_dataset")
    tokenized_test_dataset = os.path.join(out_test_dataset, "tokenized")
    os.makedirs(out_test_dataset, exist_ok=True)

    # Manifest captures stage progress so restarts skip already-completed shard work.
    progress_step1_path = os.path.join(BASE_DIR, "progress_step1.json")
    # Env override enables quick tuning without touching code.
    shard_size = max(1, int(os.environ.get("A2_STEP1_SHARD_SIZE", "50000")))
    # Bound workers for stable performance on shared cluster CPUs.
    num_workers = max(1, min(8, multiprocessing.cpu_count() - 1))

    def _now_iso():
        # UTC timestamp used in progress files for observability/debugging.
        return datetime.datetime.utcnow().isoformat() + "Z"

    def _load_json(path):
        # Best-effort manifest load: return None on missing/corrupt files to allow safe reset.
        if not os.path.exists(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    def _save_json_atomic(path, payload):
        # Atomic JSON write pattern prevents half-written manifests after interruption.
        tmp_path = path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, path)

    def _atomic_dataset_save(dataset_obj, target_path):
        # Save-to-temp + verify + rename keeps final path consistent and corruption-resistant.
        tmp_path = target_path + ".tmp"
        bak_path = target_path + ".bak"

        if os.path.exists(tmp_path):
            shutil.rmtree(tmp_path, ignore_errors=True)
        if os.path.exists(bak_path):
            shutil.rmtree(bak_path, ignore_errors=True)

        dataset_obj.save_to_disk(tmp_path)
        # Load back once to validate that the new artifact is minimally readable.
        _ = load_from_disk(tmp_path)

        if os.path.exists(target_path):
            os.rename(target_path, bak_path)
        os.rename(tmp_path, target_path)

        if os.path.exists(bak_path):
            shutil.rmtree(bak_path, ignore_errors=True)

    def _is_loadable_dataset(path):
        # A directory existing is not enough; this checks if HF can really load it.
        if not os.path.exists(path):
            return False
        try:
            _ = load_from_disk(path)
            return True
        except Exception:
            return False

    def _load_split(path):
        """Load a dataset split from disk, supporting HF saved dataset and parquet directory."""
        # Prefer saved Arrow dataset if present; fallback to parquet glob for robustness.
        try:
            return load_from_disk(path)
        except Exception:
            parquet_path = os.path.join(path, "*.parquet")
            return load_dataset(
                "parquet",
                data_files=parquet_path,
                split="train",
                cache_dir=HF_DATASETS_CACHE_DIR,
                keep_in_memory=False,
            )

    train_dataset = _load_split(deduplicated_train_dataset_path)
    test_dataset = _load_split(deduplicated_test_dataset_path)

    def _normalize_split_schema(split_name, dataset_obj):
        """
        Normalize known input schema variants.
        Returns: (normalized_dataset, mode)
          - mode="raw_text": dataset contains text to tokenize
          - mode="pretokenized": dataset already contains input_ids
        """
        cols = set(dataset_obj.column_names)

        # Common raw-text variant in provided parquet shards.
        if "text" not in cols and "extracted_text" in cols:
            dataset_obj = dataset_obj.rename_column("extracted_text", "text")
            cols = set(dataset_obj.column_names)

        if "text" in cols:
            if "warc_id" not in cols:
                # Keep schema stable for Step 1 validation even when source ID is absent.
                dataset_obj = dataset_obj.add_column(
                    "warc_id", [f"{split_name}_{i}" for i in range(len(dataset_obj))]
                )
            return dataset_obj, "raw_text"

        if "input_ids" in cols:
            keep_cols = ["input_ids"] + (["warc_id"] if "warc_id" in cols else [])
            dataset_obj = dataset_obj.select_columns(keep_cols)
            return dataset_obj, "pretokenized"

        raise ValueError(
            f"[{split_name}] Unsupported input columns: {dataset_obj.column_names}. "
            "Expected one of: ('warc_id','text'), ('warc_id','extracted_text'), or 'input_ids'."
        )

    train_dataset, train_mode = _normalize_split_schema("train", train_dataset)
    test_dataset, test_mode = _normalize_split_schema("test", test_dataset)

    # Signature fingerprints the true inputs to this stage.
    # If any critical input changes, old progress is invalidated safely.
    input_signature = {
        "train": {
            "path": deduplicated_train_dataset_path,
            "rows": int(len(train_dataset)),
        },
        "test": {
            "path": deduplicated_test_dataset_path,
            "rows": int(len(test_dataset)),
        },
        "tokenizer": GPT2_TOKENIZER_DIR,
        "eos_token_id": int(tokenizer.eos_token_id),
    }

    manifest = _load_json(progress_step1_path)
    if (
        manifest is None
        or manifest.get("stage") != "step1"
        or manifest.get("input_signature") != input_signature
    ):
        # Initialize a fresh manifest when not found, malformed, or stale.
        now = _now_iso()
        manifest = {
            "stage": "step1",
            "created_at": now,
            "updated_at": now,
            "input_signature": input_signature,
            "completed_shards": {},
            "failed_shards": {},
            "last_successful_shard": {},
        }

    def _tokenize_function(batch):
        # Core tokenization logic: no BOS/EOS auto-add from tokenizer,
        # then append EOS manually per sample to preserve document boundary signal.
        tokenized_batch = tokenizer(batch["text"], add_special_tokens=False)
        tokenized_batch["input_ids"] = [ids + [tokenizer.eos_token_id] for ids in tokenized_batch["input_ids"]]
        return tokenized_batch

    def _tokenize_split(split_name, raw_dataset, output_path, split_mode):
        # Fast exit if merged output already exists and is readable.
        if _is_loadable_dataset(output_path):
            print(f"[{split_name}] Existing tokenized dataset is loadable. Skipping rebuild.")
            return

        shard_root = os.path.join(os.path.dirname(output_path), f"{split_name}_tokenized_shards")
        os.makedirs(shard_root, exist_ok=True)

        # Compute deterministic shard boundaries from dataset length and shard size.
        num_rows = int(len(raw_dataset))
        num_shards = max(1, int(math.ceil(num_rows / float(shard_size))))

        # Load prior progress to support true resume semantics.
        completed = set(int(x) for x in manifest["completed_shards"].get(split_name, []))
        failed = set(int(x) for x in manifest["failed_shards"].get(split_name, []))

        if split_mode == "raw_text":
            remove_cols = [c for c in raw_dataset.column_names if c not in ["warc_id"]]
        elif split_mode == "pretokenized":
            remove_cols = [c for c in raw_dataset.column_names if c in ["labels", "text", "extracted_text", "url", "date"]]
        else:
            raise ValueError(f"Unknown split mode: {split_mode}")

        for shard_id in range(num_shards):
            shard_dir = os.path.join(shard_root, f"shard_{shard_id:05d}")
            # Skip shard if manifest says complete and artifact still passes loadability check.
            if shard_id in completed and _is_loadable_dataset(shard_dir):
                continue

            start_idx = shard_id * shard_size
            end_idx = min((shard_id + 1) * shard_size, num_rows)
            idxs = list(range(start_idx, end_idx))

            try:
                # Select only this shard's rows to cap in-memory working set.
                shard_ds = raw_dataset.select(idxs)

                if split_mode == "raw_text":
                    tokenized_shard = shard_ds.map(
                        _tokenize_function,
                        batched=True,
                        num_proc=num_workers,
                        batch_size=1000,
                        writer_batch_size=1000,
                        remove_columns=remove_cols,
                        desc=f"Tokenizing {split_name} shard {shard_id + 1}/{num_shards}",
                    )
                else:
                    # Input already tokenized; just drop non-required columns and persist.
                    keep_cols = ["input_ids"] + (["warc_id"] if "warc_id" in shard_ds.column_names else [])
                    tokenized_shard = shard_ds.select_columns(keep_cols)

                _atomic_dataset_save(tokenized_shard, shard_dir)

                # Update manifest state after successful shard write.
                completed.add(shard_id)
                failed.discard(shard_id)
                manifest["last_successful_shard"][split_name] = shard_id
            except Exception:
                # Persist failure state immediately so rerun can target only missing/failed shards.
                failed.add(shard_id)
                manifest["completed_shards"][split_name] = sorted(completed)
                manifest["failed_shards"][split_name] = sorted(failed)
                manifest["updated_at"] = _now_iso()
                _save_json_atomic(progress_step1_path, manifest)
                raise

            # Persist checkpointed progress after each successful shard.
            manifest["completed_shards"][split_name] = sorted(completed)
            manifest["failed_shards"][split_name] = sorted(failed)
            manifest["updated_at"] = _now_iso()
            _save_json_atomic(progress_step1_path, manifest)

        # Merge shards in order to rebuild final split artifact.
        shard_paths = [
            os.path.join(shard_root, f"shard_{sid:05d}")
            for sid in range(num_shards)
            if _is_loadable_dataset(os.path.join(shard_root, f"shard_{sid:05d}"))
        ]
        if len(shard_paths) != num_shards:
            raise RuntimeError(f"[{split_name}] Missing tokenized shard outputs during merge.")

        shard_datasets = [load_from_disk(p) for p in shard_paths]
        merged = shard_datasets[0] if len(shard_datasets) == 1 else concatenate_datasets(shard_datasets)
        _atomic_dataset_save(merged, output_path)
        print(f"[{split_name}] Saved merged tokenized dataset to: {output_path}")

    # Process both splits independently for better fault isolation.
    _tokenize_split("train", train_dataset, tokenized_train_dataset, train_mode)
    _tokenize_split("test", test_dataset, tokenized_test_dataset, test_mode)

    manifest["updated_at"] = _now_iso()
    _save_json_atomic(progress_step1_path, manifest)

    print(f"Saved tokenized train dataset to: {tokenized_train_dataset}")
    print(f"Saved tokenized test dataset to: {tokenized_test_dataset}")


    ## end your edits here  =================

    return

###!@1 END ANSWER STEP 1


# ──────────────────────────────────────────────────────
# Step 2 - Preprocessing (ALLOWED TO MODIFY)
# ──────────────────────────────────────────────────────
'''
## STEP 2: Preprocessing
----

### Objective
Load tokenized data, group it into sequences of a fixed `block_size`, and save them to disk.

### Guidelines
1. Load the tokenized dataset from `tokenized_train_dataset` and `tokenized_test_dataset`.
2. Concatenate all token sequences (`input_ids`) and group them into chunks of size `block_size`. 
3. Save the train dataset to `final_train_dataset` and the test dataset to `final_test_dataset`.
'''

#######################################
###!@2 START ANSWER STEP 2

def step_2_preprocessing():
    print(">>> Starting Step 2: Preprocessing...")
    
    ## start your edits here  =================

    # Local output locations for test split artifacts.
    out_test_dataset = os.path.join(BASE_DIR, "test_dataset")
    tokenized_test_dataset = os.path.join(out_test_dataset, "tokenized")
    final_test_dataset = os.path.join(out_test_dataset, "final")
    os.makedirs(out_test_dataset, exist_ok=True)

    # Step-2 manifest stores shard progress and carry-buffer state for resume support.
    progress_step2_path = os.path.join(BASE_DIR, "progress_step2.json")
    # Shard size controls memory-vs-overhead tradeoff during grouping.
    shard_size = max(1, int(os.environ.get("A2_STEP2_SHARD_SIZE", "50000")))

    def _now_iso():
        # UTC timestamp for progress snapshots.
        return datetime.datetime.utcnow().isoformat() + "Z"

    def _load_json(path):
        # Best-effort load so stale/corrupt manifests don't hard-fail startup.
        if not os.path.exists(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    def _save_json_atomic(path, payload):
        # Atomic update to avoid writing partial JSON if preempted mid-write.
        tmp_path = path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, path)

    def _atomic_dataset_save(dataset_obj, target_path):
        # Same durability pattern used in Step 1 for consistency and crash safety.
        tmp_path = target_path + ".tmp"
        bak_path = target_path + ".bak"

        if os.path.exists(tmp_path):
            shutil.rmtree(tmp_path, ignore_errors=True)
        if os.path.exists(bak_path):
            shutil.rmtree(bak_path, ignore_errors=True)

        dataset_obj.save_to_disk(tmp_path)
        # Verify before publish.
        _ = load_from_disk(tmp_path)

        if os.path.exists(target_path):
            os.rename(target_path, bak_path)
        os.rename(tmp_path, target_path)

        if os.path.exists(bak_path):
            shutil.rmtree(bak_path, ignore_errors=True)

    def _is_loadable_dataset(path):
        # Guard against partial directories appearing as "done".
        if not os.path.exists(path):
            return False
        try:
            _ = load_from_disk(path)
            return True
        except Exception:
            return False

    # Load tokenized train/test datasets from disk and validate both are present and loadable.
    if not os.path.exists(tokenized_train_dataset):
        raise FileNotFoundError(f"Missing tokenized train dataset at {tokenized_train_dataset}. Run Step 1 first.")
    if not os.path.exists(tokenized_test_dataset):
        raise FileNotFoundError(f"Missing tokenized test dataset at {tokenized_test_dataset}. Run Step 1 first.")

    try:
        train_tok = load_from_disk(tokenized_train_dataset)
    except Exception as e:
        raise FileNotFoundError(f"Tokenized train dataset exists but is not loadable: {tokenized_train_dataset}. Error: {e}")
    try:
        test_tok = load_from_disk(tokenized_test_dataset)
    except Exception as e:
        raise FileNotFoundError(f"Tokenized test dataset exists but is not loadable: {tokenized_test_dataset}. Error: {e}")

    if "input_ids" not in train_tok.column_names:
        raise ValueError("Tokenized train dataset must contain 'input_ids'.")
    if "input_ids" not in test_tok.column_names:
        raise ValueError("Tokenized test dataset must contain 'input_ids'.")

    # Signature guarantees resume state matches the exact tokenized inputs + block size.
    input_signature = {
        "train": {
            "path": tokenized_train_dataset,
            "rows": int(len(train_tok)),
        },
        "test": {
            "path": tokenized_test_dataset,
            "rows": int(len(test_tok)),
        },
        "block_size": int(block_size),
    }

    manifest = _load_json(progress_step2_path)
    if (
        manifest is None
        or manifest.get("stage") != "step2"
        or manifest.get("input_signature") != input_signature
    ):
        # Fresh manifest schema includes next_shard and carry_buffer for stream resume.
        now = _now_iso()
        manifest = {
            "stage": "step2",
            "created_at": now,
            "updated_at": now,
            "input_signature": input_signature,
            "completed_shards": {},
            "failed_shards": {},
            "last_successful_shard": {},
            "next_shard": {},
            "carry_buffer": {},
        }

    def _process_split(split_name, tokenized_ds, final_output_path):
        # Skip full rebuild when final merged artifact is already healthy.
        if _is_loadable_dataset(final_output_path):
            print(f"[{split_name}] Existing final dataset is loadable. Skipping rebuild.")
            return

        shard_root = os.path.join(os.path.dirname(final_output_path), f"{split_name}_final_shards")
        os.makedirs(shard_root, exist_ok=True)

        num_rows = int(len(tokenized_ds))
        num_shards = max(1, int(math.ceil(num_rows / float(shard_size))))

        # Resume state: completed/failed shard tracking + pointer + carry tokens.
        completed = set(int(x) for x in manifest["completed_shards"].get(split_name, []))
        failed = set(int(x) for x in manifest["failed_shards"].get(split_name, []))
        next_shard = int(manifest["next_shard"].get(split_name, 0))
        carry = list(manifest["carry_buffer"].get(split_name, []))

        # Start from next_shard to continue exactly where prior run left off.
        for shard_id in range(next_shard, num_shards):
            shard_dir = os.path.join(shard_root, f"shard_{shard_id:05d}")
            if shard_id in completed and _is_loadable_dataset(shard_dir):
                manifest["next_shard"][split_name] = shard_id + 1
                continue

            start_idx = shard_id * shard_size
            end_idx = min((shard_id + 1) * shard_size, num_rows)
            idxs = list(range(start_idx, end_idx))

            try:
                shard_ds = tokenized_ds.select(idxs)
                emitted_blocks = []
                # local_carry preserves remainder tokens across examples within this shard.
                local_carry = list(carry)

                for ex in shard_ds:
                    ids = ex["input_ids"]
                    if isinstance(ids, torch.Tensor):
                        ids = ids.tolist()
                    # Append incoming tokens and emit as many full blocks as possible.
                    local_carry.extend(ids)

                    # Only full block_size chunks are emitted; tail remains in carry.
                    full_len = (len(local_carry) // block_size) * block_size
                    if full_len > 0:
                        emitted_blocks.extend(
                            [
                                local_carry[i:i + block_size]
                                for i in range(0, full_len, block_size)
                            ]
                        )
                        local_carry = local_carry[full_len:]

                # Write grouped shard independently for fault isolation and resumability.
                grouped_shard = Dataset.from_dict({"input_ids": emitted_blocks})
                _atomic_dataset_save(grouped_shard, shard_dir)

                # Persist updated stream state for continuation at next shard.
                carry = local_carry
                completed.add(shard_id)
                failed.discard(shard_id)
                manifest["last_successful_shard"][split_name] = shard_id
                manifest["next_shard"][split_name] = shard_id + 1
                manifest["carry_buffer"][split_name] = carry
            except Exception:
                # Record failure immediately for precise retry on next run.
                failed.add(shard_id)
                manifest["completed_shards"][split_name] = sorted(completed)
                manifest["failed_shards"][split_name] = sorted(failed)
                manifest["updated_at"] = _now_iso()
                _save_json_atomic(progress_step2_path, manifest)
                raise

            # Save progress after each successful shard to minimize lost work.
            manifest["completed_shards"][split_name] = sorted(completed)
            manifest["failed_shards"][split_name] = sorted(failed)
            manifest["updated_at"] = _now_iso()
            _save_json_atomic(progress_step2_path, manifest)

        # Drop final incomplete remainder to preserve fixed-size training blocks.
        manifest["carry_buffer"][split_name] = []
        manifest["updated_at"] = _now_iso()
        _save_json_atomic(progress_step2_path, manifest)

        # Merge all grouped shards into one final split artifact.
        shard_paths = [
            os.path.join(shard_root, f"shard_{sid:05d}")
            for sid in range(num_shards)
            if _is_loadable_dataset(os.path.join(shard_root, f"shard_{sid:05d}"))
        ]
        if len(shard_paths) != num_shards:
            raise RuntimeError(f"[{split_name}] Missing final shard outputs during merge.")

        shard_datasets = [load_from_disk(p) for p in shard_paths]
        merged = shard_datasets[0] if len(shard_datasets) == 1 else concatenate_datasets(shard_datasets)
        _atomic_dataset_save(merged, final_output_path)
        print(f"[{split_name}] Saved merged final dataset to: {final_output_path}")

    # Run both splits with identical logic to keep behavior consistent.
    _process_split("train", train_tok, final_train_dataset)
    _process_split("test", test_tok, final_test_dataset)

    manifest["updated_at"] = _now_iso()
    _save_json_atomic(progress_step2_path, manifest)

    print(f"Saved final train dataset to: {final_train_dataset}")
    print(f"Saved final test dataset to: {final_test_dataset}")


    ## end your edits here  =================

    return 

###!@2 END ANSWER STEP 2


# ──────────────────────────────────────────────────────    
# START: Main pipeline (Data Prep) (DO NOT MODIFY)
# ──────────────────────────────────────────────────────
if __name__ == "__main__":
    print(">>> Starting ML Assignment 2 Pipeline (Part 1)...")
    t_start = time.time()

    # Step 1: Tokenization
    if not os.path.exists(tokenized_train_dataset):
        print(f"Tokenizing raw dataset from {deduplicated_train_dataset_path}...")
        step_1_tokenization()
    
    print(f"Loading tokenized dataset from {tokenized_train_dataset}...")
    try:
        tok_dataset_val = load_from_disk(tokenized_train_dataset)
    except Exception as e:
        raise FileNotFoundError(f"Failed to load dataset from {tokenized_train_dataset}. Ensure Step 1 completes correctly using save_to_disk().")
    
    # We do a quick load for schema validation
    validate_step_1(tok_dataset_val.select(range(min(10, len(tok_dataset_val)))).to_pandas())

    # Step 2: Preprocessing (Blocks, Splits, Sanity)
    if not os.path.exists(final_train_dataset):
        step_2_preprocessing()
    
    train_data = load_from_disk(final_train_dataset)
    validate_step_2(train_data)

    print(f"Part 1 Complete! You can now proceed to run the training script.")
    print(f"Total Execution Time: {time.time() - t_start:.2f}s")

# ──────────────────────────────────────────────────────
# END: Main pipeline (Data Prep) (DO NOT MODIFY)
# ──────────────────────────────────────────────────────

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
   This script should be run on a single node since it only performs preprocessing.
   Example Command:

    srun -N 1 \
        --ntasks=1\
        --partition=ds256 \
        --qos=ds256_qos \
        --reservation=<your_reservation_name> \
        -t <time> \
        /apps/run_wrapper.sh <your_script.py>
'''
