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
BASE_DIR = "hdfs:///ds256_2026/small" 
BLACKLIST_DOMAINS_DIR = "hdfs:///ds256_2026/blacklist" 
FASTTEXT_MODEL_BIN = "hdfs:///ds256_2026/model/lid.176.bin" 
PARQUET_DIR = "hdfs:///user/suhaskamath/assignment_1_parquet_output" 

# ======= SPARK SESSION ============
spark = (
    SparkSession.builder
    .appName("LLMSpark_HDFS")
    .master("yarn") # Changed from local[*] to yarn for cluster execution
    .config("spark.sql.execution.arrow.pyspark.enabled", "true")
    .config("spark.driver.memory", "8g")
    .config("spark.executor.memory", "8g")
    .config("spark.driver.maxResultSize", "4g")
    .config("spark.sql.shuffle.partitions", "200") # Increased for cluster distribution
    .config("spark.memory.fraction", "0.8")
    .getOrCreate()
)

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
#######################################

def step_1_warc_to_parquet():
    """
    Convert warc files at BASE_DIR and place the parquet file in PARQUET_DIR
    """
    print(f"Listing WARC files in HDFS directory: {BASE_DIR}")
    
    # Use Py4J to access Hadoop FileSystem API to list files on HDFS natively
    URI = spark._jvm.java.net.URI
    Path = spark._jvm.org.apache.hadoop.fs.Path
    FileSystem = spark._jvm.org.apache.hadoop.fs.FileSystem
    fs = FileSystem.get(URI(BASE_DIR), spark.sparkContext._jsc.hadoopConfiguration())
    
    status = fs.listStatus(Path(BASE_DIR))
    warc_files = [file.getPath().toString() for file in status if file.getPath().getName().endswith(".warc")]

    schema = StructType([
        StructField("warc_id", StringType(), True),
        StructField("url", StringType(), True),
        StructField("date", StringType(), True),
        StructField("html_content", StringType(), True),
        StructField("warc_filename", StringType(), True)
    ])

    # Parallelize file list and process via executors
    rdd = spark.sparkContext.parallelize(warc_files, numSlices=len(warc_files))
    records_rdd = rdd.flatMap(process_warc_file)

    df = spark.createDataFrame(records_rdd, schema=schema)

    print(f"Writing Stage 1 output to HDFS at {PARQUET_DIR}...")
    df.write.mode("overwrite").partitionBy("warc_filename").parquet(PARQUET_DIR)


#######################################
###!@2 START ANSWER STEP 2
#######################################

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
    blacklisted_domains = load_blacklist_categories()

    broadcast_blacklist = spark.sparkContext.broadcast(blacklisted_domains)

    @F.pandas_udf(BooleanType())
    def is_safe_domain(host_series: pd.Series) -> pd.Series:
        bl_set = broadcast_blacklist.value

        def check_domain(host):
            if not host or host in bl_set:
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

    output_df = df_with_domain.filter(is_safe_domain(F.col("extracted_domain"))).drop("extracted_domain")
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
    # Define a function that operates on an entire partition of rows at once
    def process_partition(iterator):
        import trafilatura # Import inside the worker!
        
        for row in iterator:
            html = row.html_content
            # Quick validation to avoid Trafilatura crashing on bad data
            if html and isinstance(html, str) and len(html) > 50:
                # Keep trafilatura arguments minimal for speed
                extracted = trafilatura.extract(html)
                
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


    """extract_udf = F.udf(lambda html: (trafilatura.extract(html) or "") if html else "", StringType())

    #Extract the text, and delete raw HTML, filter out blank rows
    output_df = input_df.withColumn("extracted_text", extract_udf(F.col("html_content"))).drop("html_content").filter(F.length(F.col("extracted_text")) > 0)"""
    ## end your edits here  =================

    return output_df

###!@3 END ANSWER STEP 3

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

    spark.sparkContext.addFile(FASTTEXT_MODEL_BIN)
    model_filename = os.path.basename(FASTTEXT_MODEL_BIN)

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

    """

    def is_english(text):
        global _fasttext_model
        
        if not text or not str(text).strip():
            return False
            
        try:
            # SAFELY check if the model exists in the worker's global namespace yet
            if '_fasttext_model' not in globals() or _fasttext_model is None:
                local_model_path = SparkFiles.get(model_filename)
                
                if not os.path.exists(local_model_path):
                    raise RuntimeError(f"Model missing on worker at: {local_model_path}")

                # Load the model and assign it to the global variable for this worker
                _fasttext_model = fasttext.load_model(local_model_path)

            # Clean and prepare the text
            clean_text = str(text).replace("\n", " ").replace("\r", " ").strip()
            
            if not clean_text:
                return False

            # Predict
            prediction = _fasttext_model.predict(clean_text)
            
            if not prediction[0] or len(prediction[0]) == 0:
                return False

            # Force pure Python types to avoid PySpark serialization crashes
            label = str(prediction[0][0])
            score = float(prediction[1][0])

            return bool((label == '__label__en') and (score >= threshold))
            
        except Exception as e:
            raise RuntimeError(f"FastText UDF crashed: {str(e)}")

    #Register UDF
    lang_udf = F.udf(is_english, BooleanType())

    #Filter
    output_df = input_df.filter(lang_udf(F.col("extracted_text")))"""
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
    # Parameters
    NGRAM_SIZE = 5
    NUM_HASHES = 24
    VOCAB_SIZE = 262144 # 2^18
    JACCARD_THRESHOLD = 0.5

    # 1. THE DIRECT VECTOR UDF
    # This bypasses JVM string arrays completely. It processes characters locally
    # in Python and outputs the exact SparseVector that LSH needs.
    @F.udf(VectorUDT())
    def fast_char_ngram_hash(text):
        from collections import Counter
        import zlib

        if not text or len(text) < NGRAM_SIZE:
            return Vectors.sparse(VOCAB_SIZE, [], [])
        
        # Using a Python generator with Counter is hyper-optimized in C
        hashes = (zlib.crc32(text[i:i+5].encode('utf-8', 'ignore')) % VOCAB_SIZE for i in range(len(text) - 4))
        counts = dict(Counter(hashes))
        
        # Spark SparseVector requires strictly sorted indices
        sorted_idx = sorted(counts.keys())
        return Vectors.sparse(VOCAB_SIZE, sorted_idx, [float(counts[i]) for i in sorted_idx])

    # --- PHASE 1: EXACT DUPLICATE PRE-FILTERING ---
    # Identical documents form massive LSH buckets that stall the cluster. 
    # We strip them out before LSH, but save their IDs to drop at the very end.
    window = Window.partitionBy("extracted_text").orderBy("warc_id")
    df_with_row = input_df.withColumn("row_num", F.row_number().over(window))
    
    exact_losers = df_with_row.filter(F.col("row_num") > 1).select(F.col("warc_id").alias("drop_id"))
    
    # The payload for LSH is now strictly unique, preventing Cartesian explosions
    df_unique = df_with_row.filter(F.col("row_num") == 1).drop("row_num")
    
    # --- PHASE 2: LIGHTWEIGHT FEATURE EXTRACTION ---
    df_features = df_unique.withColumn(
        "text_length", F.length(F.col("extracted_text"))
    ).withColumn(
        "features", fast_char_ngram_hash(F.col("extracted_text"))
    )
    
    # Strip everything except the bare minimum before caching
    df_lsh_input = df_features.select("warc_id", "features", "text_length").persist(StorageLevel.MEMORY_AND_DISK)
    
    # --- PHASE 3: LSH SIMILARITY JOIN ---
    mh = MinHashLSH(inputCol="features", outputCol="hashes", numHashTables=NUM_HASHES)
    model = mh.fit(df_lsh_input)
    
    # This will now be blazing fast because identical items were pre-filtered
    matches = model.approxSimilarityJoin(
        df_lsh_input, df_lsh_input, JACCARD_THRESHOLD, distCol="jaccard_dist"
    )
    
    # --- PHASE 4: FILTER LOSERS ---
    pairs = matches.filter(F.col("datasetA.warc_id") < F.col("datasetB.warc_id"))
    
    comparison = pairs.select(
        F.col("datasetA.warc_id").alias("id_a"),
        F.col("datasetA.text_length").alias("len_a"),
        F.col("datasetB.warc_id").alias("id_b"),
        F.col("datasetB.text_length").alias("len_b")
    )

    losers_a = comparison.filter(F.col("len_a") < F.col("len_b")).select(F.col("id_a").alias("drop_id"))
    losers_b = comparison.filter(F.col("len_b") <= F.col("len_a")).select(F.col("id_b").alias("drop_id"))
    
    # Combine LSH losers with Exact Duplicate losers
    all_losers = losers_a.union(losers_b).union(exact_losers).distinct()
    
    # --- PHASE 5: BROADCAST ANTI-JOIN ---
    # F.broadcast ensures we don't accidentally trigger a 4-hour shuffle
    output_df = input_df.join(F.broadcast(all_losers), input_df.warc_id == all_losers.drop_id, "left_anti")
    
    # Cleanup memory
    df_lsh_input.unpersist()

    """# 1. Pre-calculate the text length so we don't need the massive text column later
    df_base = input_df.withColumn("text_length", F.length(F.col("extracted_text")))

    # 2. Native JVM Character N-Grams
    df_ngram = df_base.withColumn(
        "ngrams",
        F.when(
            F.col("text_length") >= NGRAM_SIZE,
            F.expr(f"transform(sequence(1, text_length - {NGRAM_SIZE} + 1), i -> substring(extracted_text, i, {NGRAM_SIZE}))")
        ).otherwise(F.array(F.col("extracted_text")))
    )

    # 3. Hashing TF
    df_term_freq = HashingTF(
        inputCol="ngrams", 
        outputCol="features", 
        numFeatures=VOCAB_SIZE
    ).transform(df_ngram)

    # 4. CRITICAL FIX: Strip the dataframe down to the bare minimum before the LSH join!
    # We drop `extracted_text` and `ngrams` so Spark doesn't shuffle gigabytes of text.
    df_lsh_input = df_term_freq.select("warc_id", "features", "text_length").persist(StorageLevel.MEMORY_AND_DISK)

    # 5. Fit MinHash
    mh = MinHashLSH(inputCol="features", outputCol="hashes", numHashTables=NUM_HASHES)
    model = mh.fit(df_lsh_input)

    # 6. Approximate Similarity Join (Now blazing fast because the payload is tiny)
    matches = model.approxSimilarityJoin(
        df_lsh_input, df_lsh_input, JACCARD_THRESHOLD, distCol="jaccard_dist"
    )

    # 7. Filter Logic
    pairs = matches.filter(F.col("datasetA.warc_id") < F.col("datasetB.warc_id"))

    # Compare lengths using the pre-calculated integer column
    comparison = pairs.select(
        F.col("datasetA.warc_id").alias("id_a"),
        F.col("datasetA.text_length").alias("len_a"),
        F.col("datasetB.warc_id").alias("id_b"),
        F.col("datasetB.text_length").alias("len_b")
    )

    losers_a = comparison.filter(F.col("len_a") < F.col("len_b")).select(F.col("id_a").alias("drop_id"))
    losers_b = comparison.filter(F.col("len_b") <= F.col("len_a")).select(F.col("id_b").alias("drop_id"))

    all_losers = losers_a.union(losers_b).distinct()

    # 8. Join against the ORIGINAL input_df (which has the full text) to drop the losers
    output_df = input_df.join(all_losers, input_df.warc_id == all_losers.drop_id, "left_anti")

    # Free up memory explicitly
    df_lsh_input.unpersist()"""

    """#Character 5-grams: Convert text to character-level 5-grams, hash each to a vocabulary index
    ngram_udf = F.udf(lambda text: [text[i:i+NGRAM_SIZE] for i in range(len(text)-NGRAM_SIZE+1)] if text and len(text) >= NGRAM_SIZE else [text], ArrayType(StringType()))

    #Add ngrams column
    df_ngram = input_df.withColumn("ngrams", ngram_udf(F.col("extracted_text")))

    #Converts list of ngrams into a sparse vector of token counts
    df_term_freq = HashingTF(inputCol="ngrams", outputCol="features", numFeatures=VOCAB_SIZE).transform(df_ngram)

    #MinHash Signatures: Generate 24 MinHash signatures using Spark MLlib's MinHashLSH
    mh = MinHashLSH(inputCol="features", outputCol="hashes", numHashTables=NUM_HASHES)
    model = mh.fit(df_term_freq)

    #Clustering: Find similar document pairs with Jaccard distance ≤ 0.5
    matches = model.approxSimilarityJoin(df_term_freq, df_term_freq, JACCARD_THRESHOLD, distCol="jaccard_dist")

    #Filtering: Keep only the longest document from each cluster
    pairs = matches.filter(F.col("datasetA.warc_id") < F.col("datasetB.warc_id"))

    # Extract IDs and lengths to decide the loser
    # Logic: In a similar pair, the shorter document is the "loser".
    # If lengths are identical, we pick one deterministically (e.g., the one with larger ID) to drop.
    comparison = pairs.select(
        F.col("datasetA.warc_id").alias("id_a"),
        F.length(F.col("datasetA.extracted_text")).alias("len_a"),
        F.col("datasetB.warc_id").alias("id_b"),
        F.length(F.col("datasetB.extracted_text")).alias("len_b")
    )

    losers_a = comparison.filter(F.col("len_a") < F.col("len_b")).select(F.col("id_a").alias("drop_id"))
    losers_b = comparison.filter(F.col("len_b") <= F.col("len_a")).select(F.col("id_b").alias("drop_id"))

    # Combine all IDs to drop
    all_losers = losers_a.union(losers_b).distinct()


    output_df = input_df.join(all_losers, input_df.warc_id == all_losers.drop_id, "left_anti")"""
    ## end your edits here  =================

    return output_df

###!@5a END ANSWER STEP 5a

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

    # Define the tokenization logic
    def tokenize_and_pad(text):
        words = re.findall(r'\b\w+\b', text.lower())
        tokens = [(zlib.crc32(w.encode('utf-8')) & 0xffffffff) % VOCAB_SIZE for w in words]
        current_len = len(tokens)

        if current_len > MAX_LENGTH:
            # Truncate
            tokens = tokens[:MAX_LENGTH]
            attention_mask = [1] * MAX_LENGTH
        else:
            # Pad
            pad_len = MAX_LENGTH - current_len
            tokens = tokens + [PAD_ID] * pad_len
            attention_mask = [1] * current_len + [0] * pad_len

        return (tokens, attention_mask)

    # Define the output schema for the UDF (Struct with two array columns)
    output_schema = StructType([
        StructField("tokens", ArrayType(IntegerType()), False),
        StructField("attention_mask", ArrayType(IntegerType()), False)
    ])

    # Register UDF
    token_udf = F.udf(tokenize_and_pad, output_schema)

    # Apply UDF
    # This creates a single column 'data' containing the struct {tokens, attention_mask}
    processed_df = input_df.withColumn("data", token_udf(F.col("extracted_text")))

    # Flatten the struct into separate columns to match STAGE_6_SCHEMA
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
"""_t = _time.time()
step_1_warc_to_parquet()
print(f"[TIMING] Step 1 (warc->parquet): {_time.time() - _t:.2f}s")
"""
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