# -*- coding: utf-8 -*-
"""
Modified for execution on a Hadoop/YARN cluster with HDFS.
"""

import sys
import os
import subprocess
import time
import re
import zlib
import pandas as pd

import pyspark
from pyspark import SparkFiles
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import *
from pyspark.ml.feature import HashingTF, MinHashLSH
from pyspark.ml.linalg import Vectors, VectorUDT
from pyspark.sql import Window

import fasttext
import trafilatura
from warcio.archiveiterator import ArchiveIterator

# ======== PATH DEFINITIONS ===========
# TODO: Fill in your HDFS paths here (e.g., "hdfs:///user/hadoop/assignment_1/small")
BASE_DIR = "hdfs:///ds256_2026/small_1" 
BLACKLIST_DOMAINS_DIR = "hdfs:///ds256_2026/blacklist/dest" 
FASTTEXT_MODEL_BIN = "hdfs:///ds256_2026/lid.176.bin" 
PARQUET_DIR = "hdfs:///user/suhaskamath/" 

# ======= SPARK SESSION ============
spark = SparkSession.builder.appName("LLM_Preprocessing_Pipeline").getOrCreate()
sc = spark.sparkContext
spark.sparkContext.setLogLevel("ERROR")

# STEP 2 Output Schema Validator
STEP_2_SCHEMA = {
    'warc_id': 'string',
    'url': 'string',
    'date': 'string',
    'html_content': 'string'
}

# STEP 3 Output Schema Validator
STEP_3_SCHEMA = {
    'warc_id': 'string',
    'url': 'string',
    'date': 'string',
    'extracted_text': 'string'
}

# STEP 4 Output Schema Validator (same as STEP 3)
STEP_4_SCHEMA = {
    'warc_id': 'string',
    'url': 'string',
    'date': 'string',
    'extracted_text': 'string'
}

# STEP 5 Output Schema Validator (same as STEP 3)
STEP_5_SCHEMA = {
    'warc_id': 'string',
    'url': 'string',
    'date': 'string',
    'extracted_text': 'string'
}

# STEP 6 Output Schema Validator
STEP_6_SCHEMA = {
    'warc_id': 'string',
    'tokens': 'array<int>',
    'attention_mask': 'array<int>'
}

# ===== SCHEMA VALIDATORS FOR EACH STEP (DO NOT MODIFY) =====

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import *
from pyspark.storagelevel import StorageLevel

# Helper for schema validation (DO NOT MODIFY)
def validate_schema(df, expected_columns):
    """Verifies that the dataframe contains the required columns with correct types."""
    df_cols = {f.name: f.dataType.simpleString() for f in df.schema.fields}
    missing = []
    for col, type_str in expected_columns.items():
        if col not in df_cols:
            missing.append(f"{col} (missing)")
        elif type_str not in df_cols[col]:
            pass
    if missing:
        raise ValueError(f"Schema Validation Failed. Issues: {missing}")
    else:
        return

def validate_step_schema(df, step_num):
    """Validate DataFrame schema for a specific step."""
    schemas = {
        2: STEP_2_SCHEMA,
        3: STEP_3_SCHEMA,
        4: STEP_4_SCHEMA,
        5: STEP_5_SCHEMA,
        6: STEP_6_SCHEMA,
    }
    expected = schemas.get(step_num, {})
    validate_schema(df, expected)
    print(f"✓ STEP {step_num} schema validation passed!")

"""---
---
## Your Code Edits Start from Here
---
### Common Imports and Functions

List imports and functions that are used across different questions in these sections.
"""

#######################################
###!@0.1 START COMMON USER IMPORTS
#######################################
## Specify valid imports, if any, for ALL your answers  ==========
## start your edits here =================
import trafilatura

import pyspark.sql.functions as F

from pyspark.ml.feature import HashingTF

import re
import zlib

import pandas as pd
from pyspark.sql.types import BooleanType
## end your edits here =================
###!@0.1 END COMMON USER IMPORTS

#######################################
###!@0.2 START COMMON USER FUNCTIONS
#######################################
## Specify user defined functions, if any, used by multiple answers   =====
## start your edits here =================

import os
from warcio.archiveiterator import ArchiveIterator

spark.sparkContext.addFile(FASTTEXT_MODEL_BIN)
model_filename = os.path.basename(FASTTEXT_MODEL_BIN)

"""def process_warc_stream(record):
    ""
    Generator to parse a single WARC file from a distributed stream.
    Defined globally to avoid PySpark closure serialization issues.
    ""
    filepath, file_stream = record
    filename = os.path.basename(filepath)

    try:
        with file_stream.open() as stream:
            for archive_record in ArchiveIterator(stream):
                if archive_record.rec_type == 'response':
                    content_type = archive_record.http_headers.get_header('Content-Type', '')

                    if 'html' in content_type:
                        warc_id = archive_record.rec_headers.get_header('WARC-Record-ID')
                        url = archive_record.rec_headers.get_header('WARC-Target-URI')
                        date = archive_record.rec_headers.get_header('WARC-Date')

                        try:
                            content = archive_record.content_stream().read().decode('utf-8', 'replace')
                        except Exception:
                            continue

                        if content:
                            yield (warc_id, url, date, content, filename)
    except Exception:
        pass"""
def process_warc_file(hdfs_path):
    """
    Generator to parse a single WARC file streamed directly from HDFS.
    This avoids downloading massive files to the worker's local disk.
    """
    filename = os.path.basename(hdfs_path)
    
    # Use Hadoop CLI to stream the file contents directly into Python
    process = subprocess.Popen(["/usr/local/hadoop/bin/hdfs", "dfs", "-cat", hdfs_path], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    
    try:
        # stream the stdout pipe to ArchiveIterator
        for record in ArchiveIterator(process.stdout):
            if record.rec_type == 'response' and 'html' in record.http_headers.get_header('Content-Type', ''):
                warc_id = record.rec_headers.get_header('WARC-Record-ID')
                url = record.rec_headers.get_header('WARC-Target-URI')
                date = record.rec_headers.get_header('WARC-Date')

                try:
                    content = record.content_stream().read().decode('utf-8', 'replace')
                except Exception:
                    continue 

                if content:
                    yield (warc_id, url, date, content, filename)
                    
    except Exception as e:
        print(f"Error processing {hdfs_path}: {e}")
    finally:
        process.stdout.close()
        process.terminate()
        process.wait()

#######################################
###!@1 START ANSWER STEP 1

### Q1 ###################################################

def step_1_warc_to_parquet():
    """
    Convert warc files at BASE_DIR and place the parquet file in PARQUET_DIR
    """
    ## start your edits here  =================
    import subprocess
    import shutil
    import os
    from pyspark.sql.types import StructType, StructField, StringType

    # 1. Ask the driver OS to list the files on HDFS using the Hadoop CLI
    list_cmd = ['hdfs', 'dfs', '-ls', BASE_DIR]
    output = subprocess.check_output(list_cmd).decode('utf-8')
    
    # Extract the full HDFS paths for the .warc files
    warc_paths = [line.split()[-1] for line in output.strip().split('\n') if line.endswith('.warc')]

    # 2. Parallelize the PATHS (not the file data itself)
    path_rdd = spark.sparkContext.parallelize(warc_paths, len(warc_paths))

    # YARN FIX: Resolve the absolute path of the 'hdfs' executable on the driver.
    hdfs_executable = shutil.which('hdfs') or 'hdfs'

    # 3. Processing function
    def process_warc_stream(paths):
        import subprocess
        import os
        from warcio.archiveiterator import ArchiveIterator

        for hdfs_path in paths:
            filename = os.path.basename(hdfs_path)

            cat_cmd = [hdfs_executable, 'dfs', '-cat', hdfs_path]
            proc = subprocess.Popen(cat_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

            try:
                with proc.stdout as stream:
                    for record in ArchiveIterator(stream):
                        if record.rec_type == 'response':
                            content_type = record.http_headers.get_header('Content-Type', '')
                            if content_type and 'html' in content_type.lower():

                                warc_id = record.rec_headers.get_header('WARC-Record-ID')
                                url = record.rec_headers.get_header('WARC-Target-URI')
                                date = record.rec_headers.get_header('WARC-Date')

                                try:
                                    # Stream the content to keep RAM low
                                    html_content = record.content_stream().read().decode('utf-8', errors='ignore')
                                except:
                                    html_content = ""

                                # Yield unconditionally to match the exact semantics of the original code
                                yield (warc_id, url, date, html_content, filename)
            finally:
                proc.stdout.close()
                proc.terminate()
                proc.wait()

    # 4. Define Schema
    schema = StructType([
        StructField("warc_id", StringType(), True),
        StructField("url", StringType(), True),
        StructField("date", StringType(), True),
        StructField("html_content", StringType(), True),
        StructField("warc_filename", StringType(), True)
    ])

    # 5. Execute using mapPartitions (RAM efficient)
    df = path_rdd.mapPartitions(process_warc_stream).toDF(schema)

    # 6. Write to Parquet
    # This will trigger the actual processing
    df.write.mode("overwrite").partitionBy("warc_filename").parquet(PARQUET_DIR)

    print(f"Step 1 Complete: Parquet files stored in {PARQUET_DIR}")
    ## end your edits here  =================


###!@1 END ANSWER STEP 1


#######################################
###!@2 START ANSWER STEP 2
#######################################

### Q2 ###################################################

def load_blacklist_categories():
    """
    Reads domains from the blacklist directory structure on HDFS natively using Spark.
    """
    print("Loading blacklist categories from HDFS...")
    
    # Recursively load all text files from the HDFS directory
    df = spark.read.option("recursiveFileLookup", "true").text(BLACKLIST_DOMAINS_DIR)
    
    # Filter to only keep files named 'domains' or 'urls'
    df = df.withColumn("file_name", F.input_file_name())
    df = df.filter(F.col("file_name").endswith("domains") | F.col("file_name").endswith("urls"))
    
    # Filter out comments and empty lines
    clean_lines = df.filter(~F.col("value").startswith("#")) \
                    .filter(F.trim(F.col("value")) != "") \
                    .select(F.trim(F.col("value")).alias("domain"))

    # Remove 'www.' prefix if it exists
    clean_domains = clean_lines.withColumn(
        "domain",
        F.when(F.col("domain").startswith("www."), F.expr("substring(domain, 5, length(domain))"))
         .otherwise(F.col("domain"))
    )

    # Collect to driver as a python set
    blacklisted_domains = set([row['domain'] for row in clean_domains.collect()])
    return blacklisted_domains


def step_2_ingestion():
    """
    Load parquet files and filter out blacklisted domains.
    Returns DataFrame with columns: warc_id, url, date, html_content
    """
    blacklisted_domains = load_blacklist_categories()

    ## start your edits here  =================
    #Convert blacklisted domains to spark dataframes
    broadcast_blacklist = spark.sparkContext.broadcast(blacklisted_domains)

    @F.pandas_udf(BooleanType())
    def is_safe_domain(host_series: pd.Series) -> pd.Series:
        bl_set = broadcast_blacklist.value

        def check_domain(host):
            if not host:
                return True

            if host in bl_set:
                return False
            parts = host.split('.')
            for i in range(1, len(parts) - 1):
                parent_domain = '.'.join(parts[i:])
                if parent_domain in bl_set:
                    return False
            return True
        
        return host_series.apply(check_domain)

    ip_rdd = spark.read.parquet(PARQUET_DIR)

    df_with_domain = ip_rdd.withColumn(
        "extracted_domain",
        F.regexp_extract(F.col("url"), r'://(?:www\.)?([^/:\?#]+)', 1)
    )

    output_df = df_with_domain.filter(is_safe_domain(F.col("extracted_domain"))).drop("extracted_domain", "warc_filename")
    return output_df

###!@2 END ANSWER STEP 2

"""---
## Step 3: Text Extraction ***(15 points)***
----

### Objective
Extract clean, readable text content from raw HTML using the Trafilatura library.

### Reference execution time on Colab & Output Record Count on *Small* Dataset
#### Time: `2240 seconds`
#### # of records: `39,644 records`

### Input
- DataFrame with `html_content` column (from Step 2)

### Processing Steps (Guidelines)
1. Apply `trafilatura` extraction. You can exclude comments, include tables, and have `no_fallback=False`
2. Drop records that cannot be processed by `trafilatura`.
3. It is possible that `trafilatura` returns nothing. Drop such records, i.e., only records with valid extracted text must be retained.


### Output Schema
| Column | Type | Description |
|--------|------|-------------|
| warc_id | string | Unique WARC record identifier |
| url | string | Source URL |
| date | string | Crawl timestamp |
| extracted_text | string | Clean text extracted from HTML |

### Expected Output Example (Step 3)
```
root
 |-- warc_id: string (nullable = true)
 |-- url: string (nullable = true)
 |-- date: string (nullable = true)
 |-- extracted_text: string (nullable = true)

[Stage 117:>                                                        (0 + 1) / 1]
+--------------------+--------------------+--------------------+---------------------------+
|             warc_id|                 url|                date|             extracted_text|
+--------------------+--------------------+--------------------+---------------------------+
|<urn:uuid:51e562d...|https://www.viagr...|2025-12-04T19:37:35Z|产品分类\nProducts相关文...|
|<urn:uuid:9422649...|http://www.elolit...|2025-12-04T20:43:27Z|       Confinarse, encer...|
|<urn:uuid:e4642c3...|https://www.viapi...|2025-12-04T20:27:35Z|       Warenkorb ist lee...|
|<urn:uuid:85aa3aa...|http://www.empren...|2025-12-04T20:47:21Z|       ¿Qué es el delito...|
|<urn:uuid:7c4b999...|https://www.vibar...|2025-12-04T19:39:43Z|       317 Products\nΚαν...|
+--------------------+--------------------+--------------------+---------------------------+
only showing top 5 rows

Schema Validation Passed!
✓ Step 3 schema validation passed!

```
"""

#######################################
###!@3 START ANSWER STEP 3

### Q3 ###################################################

def step_3_extraction(input_df):
    """
    Args:
        input_df: DataFrame with 'html_content' (string).
    Returns:
        DataFrame: With 'extracted_text' (string) replacing html_content.
    """
    ## start your edits here  =================
    import trafilatura
    import pandas as pd
    from pyspark.sql.functions import pandas_udf, col
    from pyspark.sql.types import StringType
    from pyspark.storagelevel import StorageLevel

    from pyspark.sql import Row

    def extract_partition(iterator):
        import trafilatura

        for row in iterator:
            html = row["html_content"]

            # Original logic: return None if completely empty
            if not html:
                continue

            try:
                result = trafilatura.extract(
                    html,
                    include_comments=False,
                    include_tables=True,
                    no_fallback=False
                )

                # Original strict empty check
                if result and result.strip():
                    yield Row(
                        warc_id=row["warc_id"],
                        url=row["url"],
                        date=row["date"],
                        extracted_text=result
                    )

            except Exception:
                continue

    # Convert to RDD → process → convert back
    output_df = input_df.rdd.mapPartitions(extract_partition).toDF()
    ## end your edits here  =================

    return output_df

###!@3 END ANSWER STEP 3



"""#######################################
###!@3 START ANSWER STEP 3

### Q3 ###################################################

def step_3_extraction(input_df):
    
    Args:
        input_df: DataFrame with 'html_content' (string).
    Returns:
        DataFrame: With 'extracted_text' (string) replacing html_content.
    
    ## start your edits here  =================
    # Define a function that operates on an entire partition of rows at once
    def process_partition(iterator):
        import trafilatura # Import inside the worker!
        
        for row in iterator:
            html = row.html_content
            # Quick validation to avoid Trafilatura crashing on bad data
            if html and isinstance(html, str) and len(html) > 50:
                # Keep trafilatura arguments minimal for speed
                extracted = trafilatura.extract(html, include_tables=True, no_fallback=False)
                
                if extracted and len(extracted.strip()) > 0:
                    # Yield the exact schema expected by STEP_3_SCHEMA
                    yield (row.warc_id, row.url, row.date, extracted)

    # 1. Convert to RDD and apply mapPartitions
    processed_rdd = input_df.rdd.mapPartitions(process_partition)
    
    # 2. Rebuild the DataFrame with the exact Step 3 Schema
    schema = StructType([
        StructField("warc_id", StringType(), True),
        StructField("url", StringType(), True),
        StructField("date", StringType(), True),
        StructField("extracted_text", StringType(), True)
    ])
    
    output_df = input_df.sparkSession.createDataFrame(processed_rdd, schema=schema)


    ## end your edits here  =================

    return output_df

###!@3 END ANSWER STEP 3"""

"""---
## STEP 4: Language Identification ***(15 points)***
----

### Objective
Filter documents to retain only English content using FastText language identification.

### Reference execution time on Colab & Output Record Count on *Small* Dataset
#### Time: `40 seconds`
#### # of records: `14,303 records`

### Input
- DataFrame with `extracted_text` column (from Step 3)
- `threshold`: Minimum probability for English classification (default: 0.6). We will test your code with different thresholds.

### Processing Steps
1. Predict language for each document (`Fasttext` requires single line inputs. Handle line breaks in extracted text.)
2. Filter to retain only documents classified as English (`__label__en`) with probability ≥ threshold

### Output Schema
Same as input (records that pass the English filter)

### Expected Output Example (Step 4)
```
root
 |-- warc_id: string (nullable = true)
 |-- url: string (nullable = true)
 |-- date: string (nullable = true)
 |-- extracted_text: string (nullable = true)

[Stage 124:>                                                        (0 + 1) / 1]
+--------------------+--------------------+--------------------+--------------------+
|             warc_id|                 url|                date|      extracted_text|
+--------------------+--------------------+--------------------+--------------------+
|<urn:uuid:d119f3d...|https://snapvrs.o...|2025-12-04T20:39:17Z|As solar panels d...|
|<urn:uuid:75d7f1f...|https://fresh-tri...|2025-12-04T20:30:35Z|Diving in Jordan,...|
|<urn:uuid:bb9ce09...|https://snippets....|2025-12-04T21:11:11Z|Are RV campers a ...|
|<urn:uuid:4ed2248...|https://frigidair...|2025-12-04T20:47:04Z|Frigidaire Dryer ...|
|<urn:uuid:b0b3105...|https://soap2day....|2025-12-04T20:50:59Z|Genre\nAction\nAd...|
+--------------------+--------------------+--------------------+--------------------+
only showing top 5 rows

Schema Validation Passed!
✓ Step 4 schema validation passed!
```
"""

#######################################
###!@4 START ANSWER STEP 4

### Q4 ###################################################

def step_4_lang_id(input_df, threshold=0.6):
    """
    Args:
        input_df: DataFrame with 'extracted_text' column.
        threshold: Minimum probability for English classification (default: 0.6).
    Returns:
        DataFrame: English-only documents.
    """

    ## start your edits here  =================

    def filter_english_partition(iterator):
        import fasttext # Import inside the worker!
        
        # 1. Load the model EXACTLY ONCE per partition
        local_model_path = SparkFiles.get(model_filename)
        model = fasttext.load_model(local_model_path)
        
        CHUNK_SIZE = 1000  # Feed FastText 1000 docs at a time
        rows_chunk = []
        texts_chunk = []
        
        def process_chunk():
            # FastText C++ engine processes the whole list at once
            labels, scores = model.predict(texts_chunk)
            
            for row, label_list, score_array in zip(rows_chunk, labels, scores):
                if label_list[0] == '__label__en' and score_array[0] >= threshold:
                    yield row
                    
        for row in iterator:
            text = row.extracted_text
            if not text:
                continue
                
            # FastText will crash or silently fail if it encounters newlines
            clean_text = text.replace('\n', ' ').replace('\r', ' ')
            
            rows_chunk.append(row)
            texts_chunk.append(clean_text)
            
            # Process when we hit the chunk size
            if len(texts_chunk) >= CHUNK_SIZE:
                yield from process_chunk()
                rows_chunk.clear()
                texts_chunk.clear()
                
        # Process any remaining records in the final chunk
        if texts_chunk:
            yield from process_chunk()

    # Apply the partition-level filter
    filtered_rdd = input_df.rdd.mapPartitions(filter_english_partition)
    
    # Reconstruct the DataFrame using the input_df's existing schema
    output_df = input_df.sparkSession.createDataFrame(filtered_rdd, schema=input_df.schema)
    ## end your edits here  =================

    return output_df

###!@4 END ANSWER STEP 4

"""---
## STEP 5: Deduplication ***(30 points)***
----

### Objective
Duplicate records can be detrimental to LLM training and therefore need to be dropped. Here, you will write 2 different deduplication algorithms, one approximate and one exact, and compare the two in your report.

---
## STEP 5a: Near-Duplicate Deduplication ***(15 points)***
----

### Objective
Remove near-duplicate documents using MinHash Locality-Sensitive Hashing (LSH).

### Reference execution time on Colab & Output Record Count on *Small* Dataset
#### Time: `150 seconds`
#### # of records: `12,820 records`

### Input
- DataFrame with `extracted_text` column (from Step 4)

### Algorithm
1. **Character 5-grams**: Convert text to character-level 5-grams, hash each to a vocabulary index
2. **MinHash Signatures**: Generate 24 MinHash signatures using Spark MLlib's MinHashLSH
3. **Banding**: Split signatures into 8 bands of 3 hashes each for similarity detection
4. **Clustering**: Find similar document pairs with Jaccard distance ≤ 0.5
5. **Filtering**: Keep only the longest document from each cluster

### Configuration
| Parameter | Value | Description |
|-----------|-------|-------------|
| NGRAM_SIZE | 5 | Character n-gram length |
| NUM_HASHES | 24 | Total MinHash signatures |
| NUM_BANDS | 8 | Number of LSH bands |
| VOCAB_SIZE | 2^18 | Hash space size (262,144) |

### Output Schema
Same as input (deduplicated records)

### Expected Output Example (Step 5a)
```
root
 |-- warc_id: string (nullable = true)
 |-- url: string (nullable = true)
 |-- date: string (nullable = true)
 |-- extracted_text: string (nullable = true)

[Stage 155:======================================================>(96 + 1) / 97]
+--------------------+--------------------+--------------------+--------------------+
|             warc_id|                 url|                date|      extracted_text|
+--------------------+--------------------+--------------------+--------------------+
|         warc_id_102|http://example.co...|2025-12-04T21:02:54Z|Machine learning ...|
|         warc_id_103|http://example.co...|2025-12-04T21:02:55Z|Python is a high-...|
|<urn:uuid:caa5d51...|https://www.valte...|2025-12-04T20:38:04Z|Agentforce: The G...|
|<urn:uuid:15335f8...|https://www.vande...|2025-12-04T20:39:07Z|This Cookie Polic...|
|<urn:uuid:b5590de...|http://www.elks.o...|2025-12-04T20:06:13Z|Join the Elks!\nL...|
+--------------------+--------------------+--------------------+--------------------+
only showing top 5 rows

Schema Validation Passed!
✓ Step 5a schema validation passed!
```
"""
#######################################
###!@5a START ANSWER STEP 5a

### Q5a ###################################################

def step_5a_deduplication(input_df):
    """
    Args:
        input_df: English text dataframe.
    Returns:
        DataFrame: Deduplicated dataframe using MinHash LSH.
    """
    ## start your edits here  =================
    # This implementation is designed to be FAST on YARN.
    # The common cause of 5a taking minutes is candidate-pair explosion in approxSimilarityJoin.
    # Instead, we implement classic MinHash *banding*:
    #   - compute 24 MinHash values (Spark MinHashLSH)
    #   - group them into 8 bands of 3
    #   - any docs colliding in a band are potential near-dups
    #   - greedily keep the longest doc per band-bucket and drop all losers globally

    # ---- Parameters (tune for speed if needed) ----
    NGRAM_SIZE = 5
    NUM_HASHES = 24
    NUM_BANDS = 8
    BAND_SIZE = NUM_HASHES // NUM_BANDS  # 3
    VOCAB_SIZE = 1 << 18  # 262,144
    MAX_TEXT_CHARS = 2500
    SHINGLE_STRIDE = 4

    # For small datasets, too many shuffle partitions adds overhead.
    old_shuffle_partitions = None
    try:
        old_shuffle_partitions = spark.conf.get("spark.sql.shuffle.partitions")
        if old_shuffle_partitions and int(old_shuffle_partitions) > 96:
            spark.conf.set("spark.sql.shuffle.partitions", "96")
    except Exception:
        old_shuffle_partitions = None

    try:
        _debug = os.environ.get("STEP5A_DEBUG", "0") == "1"
        _t0 = time.time()
        def _log(msg):
            if _debug:
                print(f"[STEP5A] {msg}")

        # ---- 0) Deterministic exact dedup on normalized capped text (cheap win) ----
        base = (
            input_df
            .select("warc_id", "extracted_text")
            .withColumn("text_len", F.length("extracted_text"))
            .withColumn("capped_text", F.expr(f"substring(extracted_text, 1, {MAX_TEXT_CHARS})"))
            .withColumn("norm_text", F.lower(F.regexp_replace(F.col("capped_text"), r"\s+", " ")))
            .withColumn("fp", F.md5(F.col("norm_text")))
        )

        fp_w = Window.partitionBy("fp").orderBy(F.desc("text_len"), F.asc("warc_id"))
        base = base.withColumn("_rn", F.row_number().over(fp_w)).filter(F.col("_rn") == 1).drop("_rn")
        keep_ids = base.select("warc_id").distinct()
        _log(f"exact-dedup prepared in {time.time() - _t0:.2f}s")

        _t1 = time.time()

        # ---- 1) Strided character 5-grams -> hashed binary features ----
        base = base.withColumn(
            "end_pos",
            F.greatest(F.lit(1), F.length("norm_text") - F.lit(NGRAM_SIZE) + F.lit(1))
        )

        # IMPORTANT: Avoid array_distinct here; it's surprisingly expensive.
        # HashingTF(binary=True) already gives set semantics.
        shingled = base.filter(F.col("end_pos") >= 1).withColumn(
            "ngrams",
            F.expr(
                f"""
                transform(
                  sequence(1, greatest(end_pos, 1), {SHINGLE_STRIDE}),
                  i -> substring(norm_text, i, {NGRAM_SIZE})
                )
                """
            )
        )

        # Some Spark distributions don't accept `binary=` in the constructor.
        try:
            hashing_tf = HashingTF(
                inputCol="ngrams",
                outputCol="features",
                numFeatures=VOCAB_SIZE,
                binary=True,
            )
        except TypeError:
            hashing_tf = HashingTF(
                inputCol="ngrams",
                outputCol="features",
                numFeatures=VOCAB_SIZE,
            )
            hashing_tf.setBinary(True)

        shingled = hashing_tf.transform(shingled)

        df_lsh = (
            shingled
            .select("warc_id", "features", "text_len")
            .persist(StorageLevel.MEMORY_AND_DISK)
        )
        # Materialize once so downstream doesn't recompute shingling multiple times
        df_lsh.count()
        _log(f"shingling+features in {time.time() - _t1:.2f}s")

        _t2 = time.time()

        # ---- 2) MinHash signatures ----
        lsh = MinHashLSH(inputCol="features", outputCol="hashes", numHashTables=NUM_HASHES)
        model = lsh.fit(df_lsh)
        hashed = model.transform(df_lsh).select("warc_id", "text_len", "hashes")
        _log(f"minhash in {time.time() - _t2:.2f}s")

        _t3 = time.time()

        # ---- 3) Banding: 8 bands x 3 hashes -> band buckets ----
        exploded = (
            hashed
            .select("warc_id", "text_len", F.posexplode("hashes").alias("table_id", "hash_vec"))
            .withColumn("band_id", F.floor(F.col("table_id") / F.lit(BAND_SIZE)).cast("int"))
            .withColumn("h", F.hash("table_id", "hash_vec"))
        )

        banded = (
            exploded
            .groupBy("warc_id", "text_len", "band_id")
            .agg(F.sort_array(F.collect_list(F.struct("table_id", "h"))).alias("arr"))
            .withColumn("band_bucket", F.hash(F.col("band_id"), F.expr("transform(arr, x -> x.h)")))
            .select("warc_id", "text_len", "band_bucket")
        )

        # Winner per band bucket: longest doc; tie-break by smallest warc_id
        bw = Window.partitionBy("band_bucket").orderBy(F.desc("text_len"), F.asc("warc_id"))
        winners_per_bucket = (
            banded
            .withColumn("rn", F.row_number().over(bw))
            .filter(F.col("rn") == 1)
            .select("band_bucket", F.col("warc_id").alias("winner_id"))
        )

        losers = (
            banded
            .join(winners_per_bucket, on="band_bucket", how="inner")
            .filter(F.col("warc_id") != F.col("winner_id"))
            .select("warc_id")
            .distinct()
        )
        # Materialize losers once before final join (helps keep a single Spark job boundary)
        losers = losers.persist(StorageLevel.MEMORY_AND_DISK)
        losers.count()
        _log(f"banding+bucket winners/losers in {time.time() - _t3:.2f}s")

        _t4 = time.time()

        # Keep only exact-dedup representatives, then drop any near-dup losers.
        output_df = (
            input_df
            .join(F.broadcast(keep_ids), on="warc_id", how="inner")
            .join(losers, on="warc_id", how="left_anti")
        )

        losers.unpersist()
        _log(f"final filtering join in {time.time() - _t4:.2f}s")
        _log(f"total {time.time() - _t0:.2f}s")

        df_lsh.unpersist()
    finally:
        if old_shuffle_partitions is not None:
            try:
                spark.conf.set("spark.sql.shuffle.partitions", old_shuffle_partitions)
            except Exception:
                pass
    ## end your edits here  =================

    return output_df    



"""def step_5a_deduplication(input_df):
    
    Near-duplicate deduplication using MinHash LSH with banding.

    Key performance optimisations vs the naive version:
      1. Text is CAPPED at MAX_TEXT_CHARS before shingling – avoids exploding
         arrays for very long documents.
      2. Strided shingling (every SHINGLE_STRIDE characters) shrinks each
         document's ngram array by ~4x, making HashingTF and MinHash 4x cheaper.
      3. Cheap MD5 exact-dedup runs first to collapse true duplicates before
         the heavier LSH pass.
      4. Features are persisted + materialised once so downstream stages don't
         recompute shingling twice (once for fit, once for transform).
      5. Shuffle partitions are temporarily lowered for datasets that are small
         relative to the cluster's default partition count.
    
    from pyspark.sql import functions as F
    from pyspark.sql.window import Window
    from pyspark.ml.feature import HashingTF, MinHashLSH
    from pyspark.storagelevel import StorageLevel

    # ── Tunable parameters ────────────────────────────────────────────────────
    NGRAM_SIZE      = 5
    SHINGLE_STRIDE  = 4          # sample every 4th position → ~4x fewer ngrams
    NUM_HASHES      = 24
    VOCAB_SIZE      = 1 << 18    # 262 144
    MAX_TEXT_CHARS  = 2500       # cap text before shingling (biggest win)

    # Lower shuffle partitions temporarily to avoid scheduling overhead on
    # small datasets (the assignment's "small" dataset has ~14 k rows).
    _old_parts = spark.conf.get("spark.sql.shuffle.partitions", "200")
    spark.conf.set("spark.sql.shuffle.partitions", "96")

    try:
        # ── 0. Cheap exact dedup (MD5 on capped+normalised text) ─────────────
        # Collapses true duplicates cheaply before the expensive LSH pass.
        base = (
            input_df
            .select("warc_id", "extracted_text")
            .withColumn("text_len", F.length("extracted_text"))
            .withColumn(
                "norm_text",
                F.lower(
                    F.regexp_replace(
                        F.substring("extracted_text", 1, MAX_TEXT_CHARS),
                        r"\s+", " "
                    )
                )
            )
            .withColumn("fp", F.md5("norm_text"))
        )

        fp_win = Window.partitionBy("fp").orderBy(F.desc("text_len"), F.asc("warc_id"))
        exact_reps = (
            base
            .withColumn("_rn", F.row_number().over(fp_win))
            .filter(F.col("_rn") == 1)
            .drop("_rn")
        )
        keep_ids = exact_reps.select("warc_id")   # exact-dedup survivors

        # ── 1. Strided character n-grams ──────────────────────────────────────
        # sequence(1, end_pos, SHINGLE_STRIDE) samples every 4th start position,
        # reducing array size from O(N) to O(N/4) with minimal accuracy loss.
        shingled = exact_reps.withColumn(
            "ngrams",
            F.expr(
                f"transform("
                f"  sequence(1, greatest(1, length(norm_text) - {NGRAM_SIZE} + 1), {SHINGLE_STRIDE}),"
                f"  i -> substring(norm_text, i, {NGRAM_SIZE})"
                f")"
            )
        )

        # ── 2. HashingTF (binary=True → set semantics, better for Jaccard) ───
        try:
            htf = HashingTF(inputCol="ngrams", outputCol="features",
                            numFeatures=VOCAB_SIZE, binary=True)
        except TypeError:
            htf = HashingTF(inputCol="ngrams", outputCol="features",
                            numFeatures=VOCAB_SIZE)
            htf.setBinary(True)

        features_df = (
            htf.transform(shingled)
            .select("warc_id", "text_len", "features")
            .persist(StorageLevel.MEMORY_AND_DISK)
        )
        # Materialise once so fit() and transform() don't recompute shingling.
        features_df.count()

        # ── 3. MinHash signatures ─────────────────────────────────────────────
        lsh   = MinHashLSH(inputCol="features", outputCol="hashes",
                           numHashTables=NUM_HASHES)
        model = lsh.fit(features_df)
        hashed = (
            model.transform(features_df)
            .select("warc_id", "text_len", "hashes")
        )

        # ── 4. Banding: 1 bucket per hash table (Spark's default banding) ────
        # Each row in hashes[] is already one band bucket produced by Spark's
        # MinHashLSH implementation.  We explode and assign a scalar bucket ID.
        buckets = (
            hashed
            .select(
                "warc_id", "text_len",
                F.posexplode("hashes").alias("table_id", "hash_vec")
            )
            .withColumn("bucket_id", F.hash("table_id", "hash_vec"))
        )

        # ── 5. Keep longest doc per bucket; collect winners ───────────────────
        bw = Window.partitionBy("bucket_id").orderBy(F.desc("text_len"), F.asc("warc_id"))
        winners = (
            buckets
            .withColumn("rn", F.row_number().over(bw))
            .filter(F.col("rn") == 1)
            .select("warc_id")
            .distinct()
        )

        # ── 6. Losers = exact-dedup survivors that never won any bucket ──────
        # winners is a set of warc_ids that won at least one bucket.
        # Any doc that went through LSH but is NOT in winners is a loser.
        losers = (
            features_df
            .select("warc_id")
            .join(winners, on="warc_id", how="left_anti")
            .persist(StorageLevel.MEMORY_AND_DISK)
        )
        losers.count()   # materialise before the final join

        # ── 7. Final output: exact survivors minus near-dup losers ───────────
        output_df = (
            input_df
            .join(F.broadcast(keep_ids), on="warc_id", how="inner")
            .join(losers, on="warc_id", how="left_anti")
        )

        losers.unpersist()
        features_df.unpersist()

    finally:
        spark.conf.set("spark.sql.shuffle.partitions", _old_parts)

    return output_df"""

###!@5a END ANSWER STEP 5a

"""#######################################
###!@5a START ANSWER STEP 5a

### Q5a ###################################################
def step_5a_deduplication(input_df):
    
    Args:
        input_df: English text dataframe.
    Returns:
        DataFrame: Deduplicated dataframe using MinHash LSH.
    
    ## start your edits here  =================
    # This implementation is designed to be FAST on YARN.
    # The common cause of 5a taking minutes is candidate-pair explosion in approxSimilarityJoin.
    # Instead, we implement classic MinHash *banding*:
    #   - compute 24 MinHash values (Spark MinHashLSH)
    #   - group them into 8 bands of 3
    #   - any docs colliding in a band are potential near-dups
    #   - greedily keep the longest doc per band-bucket and drop all losers globally

    # ---- Parameters (tune for speed if needed) ----
    NGRAM_SIZE = 5
    NUM_HASHES = 24
    NUM_BANDS = 8
    BAND_SIZE = NUM_HASHES // NUM_BANDS  # 3
    VOCAB_SIZE = 1 << 18  # 262,144
    MAX_TEXT_CHARS = 2500
    SHINGLE_STRIDE = 4

    # For small datasets, too many shuffle partitions adds overhead.
    old_shuffle_partitions = None
    try:
        old_shuffle_partitions = spark.conf.get("spark.sql.shuffle.partitions")
        if old_shuffle_partitions and int(old_shuffle_partitions) > 96:
            spark.conf.set("spark.sql.shuffle.partitions", "96")
    except Exception:
        old_shuffle_partitions = None

    try:
        _debug = os.environ.get("STEP5A_DEBUG", "0") == "1"
        _t0 = time.time()
        def _log(msg):
            if _debug:
                print(f"[STEP5A] {msg}")

        # ---- 0) Deterministic exact dedup on normalized capped text (cheap win) ----
        base = (
            input_df
            .select("warc_id", "extracted_text")
            .withColumn("text_len", F.length("extracted_text"))
            .withColumn("capped_text", F.expr(f"substring(extracted_text, 1, {MAX_TEXT_CHARS})"))
            .withColumn("norm_text", F.lower(F.regexp_replace(F.col("capped_text"), r"\s+", " ")))
            .withColumn("fp", F.md5(F.col("norm_text")))
        )

        fp_w = Window.partitionBy("fp").orderBy(F.desc("text_len"), F.asc("warc_id"))
        base = base.withColumn("_rn", F.row_number().over(fp_w)).filter(F.col("_rn") == 1).drop("_rn")
        keep_ids = base.select("warc_id").distinct()
        _log(f"exact-dedup prepared in {time.time() - _t0:.2f}s")

        _t1 = time.time()

        # ---- 1) Strided character 5-grams -> hashed binary features ----
        base = base.withColumn(
            "end_pos",
            F.greatest(F.lit(1), F.length("norm_text") - F.lit(NGRAM_SIZE) + F.lit(1))
        )

        # IMPORTANT: Avoid array_distinct here; it's surprisingly expensive.
        # HashingTF(binary=True) already gives set semantics.
        shingled = base.filter(F.col("end_pos") >= 1).withColumn(
            "ngrams",
            F.expr(
                f""
                transform(
                  sequence(1, greatest(end_pos, 1), {SHINGLE_STRIDE}),
                  i -> substring(norm_text, i, {NGRAM_SIZE})
                )
                ""
            )
        )

        # Some Spark distributions don't accept `binary=` in the constructor.
        try:
            hashing_tf = HashingTF(
                inputCol="ngrams",
                outputCol="features",
                numFeatures=VOCAB_SIZE,
                binary=True,
            )
        except TypeError:
            hashing_tf = HashingTF(
                inputCol="ngrams",
                outputCol="features",
                numFeatures=VOCAB_SIZE,
            )
            hashing_tf.setBinary(True)

        shingled = hashing_tf.transform(shingled)

        df_lsh = (
            shingled
            .select("warc_id", "features", "text_len")
            .persist(StorageLevel.MEMORY_AND_DISK)
        )
        # Materialize once so downstream doesn't recompute shingling multiple times
        df_lsh.count()
        _log(f"shingling+features in {time.time() - _t1:.2f}s")

        _t2 = time.time()

        # ---- 2) MinHash signatures ----
        lsh = MinHashLSH(inputCol="features", outputCol="hashes", numHashTables=NUM_HASHES)
        model = lsh.fit(df_lsh)
        hashed = model.transform(df_lsh).select("warc_id", "text_len", "hashes")
        _log(f"minhash in {time.time() - _t2:.2f}s")

        _t3 = time.time()

        # ---- 3) Banding: 8 bands x 3 hashes -> band buckets ----
        exploded = (
            hashed
            .select("warc_id", "text_len", F.posexplode("hashes").alias("table_id", "hash_vec"))
            .withColumn("band_id", F.floor(F.col("table_id") / F.lit(BAND_SIZE)).cast("int"))
            .withColumn("h", F.hash("table_id", "hash_vec"))
        )

        banded = (
            exploded
            .groupBy("warc_id", "text_len", "band_id")
            .agg(F.sort_array(F.collect_list(F.struct("table_id", "h"))).alias("arr"))
            .withColumn("band_bucket", F.hash(F.col("band_id"), F.expr("transform(arr, x -> x.h)")))
            .select("warc_id", "text_len", "band_bucket")
        )

        # Winner per band bucket: longest doc; tie-break by smallest warc_id
        bw = Window.partitionBy("band_bucket").orderBy(F.desc("text_len"), F.asc("warc_id"))
        winners_per_bucket = (
            banded
            .withColumn("rn", F.row_number().over(bw))
            .filter(F.col("rn") == 1)
            .select("band_bucket", F.col("warc_id").alias("winner_id"))
        )

        losers = (
            banded
            .join(winners_per_bucket, on="band_bucket", how="inner")
            .filter(F.col("warc_id") != F.col("winner_id"))
            .select("warc_id")
            .distinct()
        )
        # Materialize losers once before final join (helps keep a single Spark job boundary)
        losers = losers.persist(StorageLevel.MEMORY_AND_DISK)
        losers.count()
        _log(f"banding+bucket winners/losers in {time.time() - _t3:.2f}s")

        _t4 = time.time()

        # Keep only exact-dedup representatives, then drop any near-dup losers.
        output_df = (
            input_df
            .join(F.broadcast(keep_ids), on="warc_id", how="inner")
            .join(losers, on="warc_id", how="left_anti")
        )

        losers.unpersist()
        _log(f"final filtering join in {time.time() - _t4:.2f}s")
        _log(f"total {time.time() - _t0:.2f}s")

        df_lsh.unpersist()
    finally:
        if old_shuffle_partitions is not None:
            try:
                spark.conf.set("spark.sql.shuffle.partitions", old_shuffle_partitions)
            except Exception:
                pass
    ## end your edits here  =================

    return output_df

###!@5a END ANSWER STEP 5a"""

"""---
## STEP 5b: Exact Deduplication ***(15 points)***
----

### Objective
Remove duplicate documents using exact deduplication using an MD5 fingerprint.

### Reference execution time on Colab & Output Record Count on *Small* Dataset
#### Time: `5 seconds`
#### # of records: `12,962 records`

### Input
- DataFrame with `extracted_text` column (from Step 4)

### Algorithm
1. Calculate the MD5 hash for each record.
2. Retain only one record per hash group.


### Output Schema
Same as input (deduplicated records)

### Expected Output Example (Step 5b)
```
root
 |-- warc_id: string (nullable = true)
 |-- url: string (nullable = true)
 |-- date: string (nullable = true)
 |-- extracted_text: string (nullable = true)

[Stage 155:======================================================>(96 + 1) / 97]
+--------------------+--------------------+--------------------+--------------------+
|             warc_id|                 url|                date|      extracted_text|
+--------------------+--------------------+--------------------+--------------------+
|         warc_id_102|http://example.co...|2025-12-04T21:02:54Z|Machine learning ...|
|         warc_id_103|http://example.co...|2025-12-04T21:02:55Z|Python is a high-...|
|<urn:uuid:caa5d51...|https://www.valte...|2025-12-04T20:38:04Z|Agentforce: The G...|
|<urn:uuid:15335f8...|https://www.vande...|2025-12-04T20:39:07Z|This Cookie Polic...|
|<urn:uuid:b5590de...|http://www.elks.o...|2025-12-04T20:06:13Z|Join the Elks!\nL...|
+--------------------+--------------------+--------------------+--------------------+
only showing top 5 rows

Schema Validation Passed!
✓ Step 5b schema validation passed!
```
"""

#######################################
###!@5b START ANSWER STEP 5b

### Q5b ###################################################
def step_5b_deduplication(input_df):
    """
    Args:
        input_df: English text dataframe.
    Returns:
        DataFrame: Deduplicated dataframe.
    """

    ## start your edits here  =================
    # Calculate the MD5 hash for each record
    df_with_hash = input_df.withColumn("md5_fingerprint", F.md5(F.col("extracted_text")))

    # Retain only one record per hash group
    output_df = df_with_hash.dropDuplicates(["md5_fingerprint"]).drop("md5_fingerprint")
    ## end your edits here  =================

    return output_df

###!@5b END ANSWER STEP 5b

"""---
## STEP 6: Tokenization ***(20 points)***
----

### Objective
Convert cleaned text into fixed-length token sequences suitable for LLM training.

### Reference execution time on Colab & Output Record Count on *Small* Dataset
#### Time: `18 seconds`
#### # of records: `12,820 (LSH) or 12,962 (MD5) records`

### Input
- DataFrame with text column (`extracted_text`, `cleaned_text`, or `text`)

### Tokenization Backends
| Backend | Description |
|---------|-------------|
| `regex` | Word-level tokenization using `\b\w+\b` pattern, hash-based IDs (default) |
| `whitespace` | Simple space-split tokenization, hash-based IDs |
| `sentencepiece` | Subword tokenization (requires model_path) |

### Parameters
| Parameter | Default | Description |
|-----------|---------|-------------|
| max_length | 512 | Maximum sequence length |
| vocab_size | 50000 | Hash space for token IDs |
| pad_id | 0 | Padding token ID |

### Output Schema
| Column | Type | Description |
|--------|------|-------------|
| warc_id | string | Unique WARC record identifier |
| tokens | array<int> | Token IDs (padded to max_length) |
| attention_mask | array<int> | 1 for real tokens, 0 for padding |

### Expected Output Example (Step 6)
```
root
 |-- warc_id: string (nullable = true)
 |-- tokens: array (nullable = true)
 |    |-- element: integer (containsNull = true)
 |-- attention_mask: array (nullable = true)
 |    |-- element: integer (containsNull = true)

+--------------------+--------------------+--------------------+
|             warc_id|              tokens|      attention_mask|
+--------------------+--------------------+--------------------+
|         warc_id_102|[8969, 22291, 342...|[1, 1, 1, 1, 1, 1...|
|<urn:uuid:11e4b22...|[26423, 23563, 48...|[1, 1, 1, 1, 1, 1...|
|<urn:uuid:b929105...|[7260, 111, 9755,...|[1, 1, 1, 1, 1, 1...|
|<urn:uuid:e26e300...|[37479, 10280, 10...|[1, 1, 1, 1, 1, 1...|
|<urn:uuid:d119f3d...|[11201, 47384, 31...|[1, 1, 1, 1, 1, 1...|
+--------------------+--------------------+--------------------+
only showing top 5 rows

Schema Validation Passed!
✓ Step 6 schema validation passed!
```
"""

#######################################
###!@6 START ANSWER STEP 6

### Q6 ###################################################

def step_6_tokenization(input_df):
    """
    Tokenize text. Stdlib-only (no external libs) or sentencepiece.
    Args:
        input_df: Cleaned text dataframe.
    Returns:
        DataFrame: Columns ['warc_id', 'tokens', 'attention_mask']
    """

    ## start your edits here  =================
    # Parameters
    MAX_LENGTH = 512
    VOCAB_SIZE = 50000
    PAD_ID = 0

    output_schema = StructType([
        StructField("tokens", ArrayType(IntegerType()), True),
        StructField("attention_mask", ArrayType(IntegerType()), True)
    ])

    @F.pandas_udf(output_schema)
    def tokenize_and_pad_udf(text_series: pd.Series) -> pd.DataFrame:
        def tokenize(text):
            if not text:
                return [PAD_ID] * MAX_LENGTH, [0] * MAX_LENGTH
            words = re.findall(r'\b\w+\b', text.lower())
            tokens = [(zlib.crc32(w.encode('utf-8')) & 0xffffffff) % VOCAB_SIZE for w in words]
            n = len(tokens)
            if n >= MAX_LENGTH:
                return tokens[:MAX_LENGTH], [1] * MAX_LENGTH
            pad = MAX_LENGTH - n
            return tokens + [PAD_ID] * pad, [1] * n + [0] * pad

        results = text_series.apply(tokenize)
        return pd.DataFrame({
            "tokens": [r[0] for r in results],
            "attention_mask": [r[1] for r in results]
        })

    processed_df = input_df.withColumn("data", tokenize_and_pad_udf(F.col("extracted_text")))
    output_df = processed_df.select(
        "warc_id",
        F.col("data.tokens").alias("tokens"),
        F.col("data.attention_mask").alias("attention_mask")
    )
    ## end your edits here  =================

    return output_df

###!@6 END ANSWER STEP 6

###!@7 START ANSWER SET EVALUATION
# ========== *** DO NOT MODIFY *** ========== #
import time as _time
print(">>> Starting Pipeline Execution...")
t0 = _time.time()

# 1. Convert the warc files to parquet
_t = _time.time()
step_1_warc_to_parquet()
print(f"[TIMING] Step 1 (warc->parquet): {_time.time() - _t:.2f}s")

# 2. Parse and url filtering
_t = _time.time()
df_s2 = step_2_ingestion().persist(StorageLevel.MEMORY_AND_DISK)
validate_step_schema(df_s2, 2)
_n2 = df_s2.count()
print(f"[TIMING] Step 2 (ingestion+filter): {_time.time() - _t:.2f}s | rows={_n2}")

# 3. Text extraction
_t = _time.time()
df_s3 = step_3_extraction(df_s2).persist(StorageLevel.MEMORY_AND_DISK)
validate_step_schema(df_s3, 3)
_n3 = df_s3.count()
df_s2.unpersist()
print(f"[TIMING] Step 3 (extraction): {_time.time() - _t:.2f}s | rows={_n3}")

# 4. Language Identification
_t = _time.time()
df_s4 = step_4_lang_id(df_s3).persist(StorageLevel.MEMORY_AND_DISK)
validate_step_schema(df_s4, 4)
_n4 = df_s4.count()
df_s3.unpersist()
print(f"[TIMING] Step 4 (lang id): {_time.time() - _t:.2f}s | rows={_n4}")

# 5a. Deduplication (LSH)
_t = _time.time()
df_s5a = step_5a_deduplication(df_s4).persist(StorageLevel.MEMORY_AND_DISK)
validate_step_schema(df_s5a, 5)
_n5a = df_s5a.count()
print(f"[TIMING] Step 5a (LSH dedup): {_time.time() - _t:.2f}s | rows={_n5a}")

# 5b. Deduplication (MD5)
_t = _time.time()
df_s5b = step_5b_deduplication(df_s4).persist(StorageLevel.MEMORY_AND_DISK)
validate_step_schema(df_s5b, 5)
_n5b = df_s5b.count()
df_s4.unpersist()
print(f"[TIMING] Step 5b (MD5 dedup): {_time.time() - _t:.2f}s | rows={_n5b}")

# 6. Tokenization
_t = _time.time()
df_final_a = step_6_tokenization(df_s5a).persist(StorageLevel.MEMORY_AND_DISK)
validate_step_schema(df_final_a, 6)
_n6a = df_final_a.count()
df_s5a.unpersist()
print(f"[TIMING] Step 6a (tokenization from LSH): {_time.time() - _t:.2f}s | rows={_n6a}")

# 6. Tokenization
_t = _time.time()
df_final_b = step_6_tokenization(df_s5b).persist(StorageLevel.MEMORY_AND_DISK)
validate_step_schema(df_final_b, 6)
_n6b = df_final_b.count()
df_s5b.unpersist()
print(f"[TIMING] Step 6b (tokenization from MD5): {_time.time() - _t:.2f}s | rows={_n6b}")

print(f"E2E time: {_time.time() - t0:.2f}s")
# ========== *** DO NOT MODIFY *** ========== #
###!@7 END ANSWER SET EVALUATION
