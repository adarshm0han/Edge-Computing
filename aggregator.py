"""
Federated Averaging + Evaluation for Lambda Aggregator.

USE THIS FILE IN YOUR LAMBDA FUNCTION (numpy only — NO PyTorch).

This file provides:
  - federated_average()  — weighted FedAvg on numpy state dicts
  - lenet5_forward()     — numpy-only LeNet-5 forward pass
  - evaluate_model()     — compute accuracy and loss on test set
  - load_test_data()     — load test images from S3 tar.gz
  - save_npz() / load_npz() — .npz serialization helpers

"""

import io
import os
import json
import tarfile
import logging

import boto3
import numpy as np
from PIL import Image
import re
from urllib.parse import unquote_plus
from botocore.exceptions import ClientError

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("aggregator")

# MNIST normalization constants (same as torchvision default)
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081

# S3 key prefixes
MODELS_PREFIX = "models/"
UPDATES_PREFIX = "updates/"
METRICS_PREFIX = "metrics/"

# S3 client (reused across warm Lambda invocations)
s3_client = boto3.client("s3", region_name="us-west-2")

iot_client = boto3.client("iot", region_name="us-west-2")
_cached_iot_data_client = None

ROUND_TOPIC = f"fl/1233380241/next-round"

# Test data cache (persists across warm invocations)
_cached_test_data = None


# ============================================================================
# FedAvg Aggregation (numpy)
# ============================================================================

def federated_average(client_updates):
    """Weighted Federated Averaging.

    Computes:
      global_weights[k] = SUM( (n_i / n_total) * client_weights_i[k] )

    Args:
        client_updates: list of (state_dict, num_samples) tuples.
            state_dict: dict of numpy arrays (keys = layer names)
            num_samples: int — how many training samples that client used

    Returns:
        dict of numpy arrays — the aggregated global model state_dict.

    Example:
        # After downloading all client .npz files:
        client_updates = [
            (load_npz(client_0_bytes), 600),
            (load_npz(client_1_bytes), 600),
            ...
        ]
        global_sd = federated_average(client_updates)
        save_npz(global_sd)  # upload to S3
    """
    if not client_updates:
        raise ValueError("No client updates to aggregate")

    total = sum(n for _, n in client_updates)
    if total == 0:
        raise ValueError("Total samples across all clients is 0")

    first = client_updates[0][0]
    result = {k: np.zeros_like(first[k], dtype=np.float64) for k in first}

    for sd, n in client_updates:
        w = n / total
        for k in result:
            result[k] += w * sd[k].astype(np.float64)

    return {k: v.astype(first[k].dtype) for k, v in result.items()}


# ============================================================================
# .npz Serialization Helpers
# ============================================================================

def save_npz(state_dict):
    """Serialize a numpy state_dict to .npz bytes.

    Args:
        state_dict: dict of numpy arrays (e.g., from federated_average())

    Returns:
        bytes — .npz content, ready for s3.put_object(Body=...)
    """
    buf = io.BytesIO()
    np.savez(buf, **state_dict)
    return buf.getvalue()


def load_npz(data):
    """Deserialize .npz bytes to a dict of numpy arrays.

    Args:
        data: bytes — raw .npz content from s3.get_object()["Body"].read()

    Returns:
        dict of numpy arrays (keys = layer names)
    """
    npz = np.load(io.BytesIO(data))
    return {k: npz[k] for k in npz.files}


# ============================================================================
# Numpy-only LeNet-5 Forward Pass (for evaluation in Lambda)
# ============================================================================

def _conv2d(x, w, b, pad=0):
    """2D convolution. x: (N,C,H,W), w: (F,C,kH,kW), b: (F,)."""
    if pad > 0:
        x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    N, C, H, W = x.shape
    F, _, kH, kW = w.shape
    oH, oW = H - kH + 1, W - kW + 1
    out = np.zeros((N, F, oH, oW))
    for f in range(F):
        for i in range(oH):
            for j in range(oW):
                out[:, f, i, j] = np.sum(
                    x[:, :, i:i+kH, j:j+kW] * w[f], axis=(1, 2, 3)
                ) + b[f]
    return out


def _relu(x):
    return np.maximum(0, x)


def _max_pool2d(x, size=2):
    N, C, H, W = x.shape
    oH, oW = H // size, W // size
    out = np.zeros((N, C, oH, oW))
    for i in range(oH):
        for j in range(oW):
            out[:, :, i, j] = x[:, :,
                                i*size:(i+1)*size,
                                j*size:(j+1)*size].max(axis=(2, 3))
    return out


def _linear(x, w, b):
    return x @ w.T + b


def lenet5_forward(sd, images):
    """Forward pass through LeNet-5 using numpy arrays only.

    Args:
        sd: dict of numpy arrays (model state_dict with keys:
            conv1.weight, conv1.bias, conv2.weight, conv2.bias,
            fc1.weight, fc1.bias, fc2.weight, fc2.bias,
            fc3.weight, fc3.bias)
        images: numpy array of shape (N, 1, 28, 28) — preprocessed MNIST images

    Returns:
        numpy array of shape (N, 10) — logits (unnormalized class scores)
    """
    x = images
    x = _max_pool2d(_relu(_conv2d(x, sd['conv1.weight'], sd['conv1.bias'], pad=2)), 2)
    x = _max_pool2d(_relu(_conv2d(x, sd['conv2.weight'], sd['conv2.bias'])), 2)
    x = x.reshape(x.shape[0], -1)
    x = _relu(_linear(x, sd['fc1.weight'], sd['fc1.bias']))
    x = _relu(_linear(x, sd['fc2.weight'], sd['fc2.bias']))
    x = _linear(x, sd['fc3.weight'], sd['fc3.bias'])
    return x


# ============================================================================
# Evaluation Helpers
# ============================================================================

def cross_entropy_loss(logits, labels):
    """Compute cross-entropy loss (numpy).

    Args:
        logits: (N, C) float array — raw model output
        labels: (N,) int array — ground truth class indices

    Returns:
        float — mean cross-entropy loss
    """
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return float(-log_probs[np.arange(len(labels)), labels].mean())


def transform_image(img):
    """Convert a PIL image to normalized numpy array.

    Args:
        img: PIL Image

    Returns:
        numpy array of shape (1, 28, 28) — normalized grayscale image
    """
    img = img.convert("L").resize((28, 28))
    arr = np.array(img, dtype=np.float32) / 255.0
    return ((arr - MNIST_MEAN) / MNIST_STD).reshape(1, 28, 28)


def load_test_data(global_bucket):
    """Download test set from S3 and return as numpy arrays.

    Caches in memory across warm Lambda invocations.
    Test data (labels.csv, archives/test.tar.gz) is in global-bucket.

    Args:
        global_bucket: global-bucket name (e.g., "{ASU_ID}-global-bucket")

    Returns:
        (images, labels) tuple:
            images: numpy array (N, 1, 28, 28) float32
            labels: numpy array (N,) int64
    """
    global _cached_test_data
    if _cached_test_data is not None:
        return _cached_test_data

    logger.info("Loading test set from S3 (one-time cache) ...")

    # Labels
    resp = s3_client.get_object(Bucket=global_bucket, Key="labels.csv")
    content = resp["Body"].read().decode()
    labels_map = {}
    for line in content.strip().split("\n")[1:]:
        parts = line.strip().split(",")
        labels_map[parts[0]] = int(parts[2])

    # Test images
    resp = s3_client.get_object(Bucket=global_bucket, Key="archives/test.tar.gz")
    tar_bytes = resp["Body"].read()

    images = []
    targets = []
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tar:
        for member in tar.getmembers():
            if not member.name.endswith(".png"):
                continue
            filename = os.path.basename(member.name)
            if filename not in labels_map:
                continue
            f = tar.extractfile(member)
            img = Image.open(io.BytesIO(f.read()))
            images.append(transform_image(img))
            targets.append(labels_map[filename])

    images_np = np.concatenate(images, axis=0).reshape(len(images), 1, 28, 28)
    labels_np = np.array(targets, dtype=np.int64)
    _cached_test_data = (images_np, labels_np)
    logger.info(f"Test set cached: {len(images)} images")
    return _cached_test_data


def evaluate_model(sd, test_images, test_labels):
    """Evaluate a model state_dict on the test set.

    Args:
        sd: dict of numpy arrays (model state_dict)
        test_images: numpy array (N, 1, 28, 28)
        test_labels: numpy array (N,) int64

    Returns:
        dict with keys:
            "accuracy": float (0.0-1.0)
            "loss": float (cross-entropy)
            "total": int (number of test samples)
            "correct": int (number correct)

    Example:
        images, labels = load_test_data(global_bucket)
        result = evaluate_model(global_sd, images, labels)
        # result["accuracy"] → 0.9729
        # result["loss"] → 0.0862
    """
    logits = lenet5_forward(sd, test_images)
    preds = logits.argmax(axis=1)
    acc = float((preds == test_labels).mean())
    loss = cross_entropy_loss(logits, test_labels)
    return {
        "accuracy": acc,
        "loss": loss,
        "total": len(test_labels),
        "correct": int((preds == test_labels).sum()),
    }


# ============================================================================
# TODO: Implement your Lambda handler below
# ============================================================================
def s3_key_exists(bucket, key):
    try:
        s3_client.head_object(Bucket=bucket, Key=key)
        return True
    except ClientError as e:
        code = e.response["Error"].get("Code", "")
        if code in ("404", "NoSuchKey", "NotFound"):
            return False
        raise

def parse_round_and_worker(key):
        """Parse round_id and worker_id from S3 key like 'updates/r_{R}/w_{W}.npz'."""
        match = re.search(r"local_model_round_(\d+)_worker_(\d+)\.npz$", key)
        if not match:
            raise ValueError(f"Unexpected local model key: {key}")
        return int(match.group(1)), int(match.group(2))

def list_round_updates(bucket, round_id):
    """List all update keys for a given round."""
    worker_to_key = {}
    prefix = f"{UPDATES_PREFIX}local_model_round_{round_id}_"
    paginator = s3_client.get_paginator("list_objects_v2")
    pages = paginator.paginate(Bucket=bucket, Prefix=prefix)
    for page in pages:
        if "Contents" not in page:
            continue
        for obj in page["Contents"]:
            key = obj["Key"]
            _, worker_id = parse_round_and_worker(key)
            worker_to_key[worker_id] = key
    return worker_to_key

def get_iot_data_client():
    global _cached_iot_data_client
    if _cached_iot_data_client is None:
        endpoint = iot_client.describe_endpoint(endpointType="iot:Data-ATS")["endpointAddress"]
        _cached_iot_data_client = boto3.client(
            "iot-data",
            region_name="us-west-2",
            endpoint_url=f"https://{endpoint}",
        )
    return _cached_iot_data_client

def publish_next_round(round_number, total_rounds):
    payload = json.dumps({
        "round_number": round_number,
        "num_rounds": total_rounds,
    }).encode("utf-8")

    get_iot_data_client().publish(
        topic=ROUND_TOPIC,
        qos=1,
        payload=payload,
    )

    logger.info(
        "Published next-round trigger to %s: %s",
        ROUND_TOPIC,
        payload.decode("utf-8"),
    )

def handler(event, context):
    """Lambda handler — triggered by S3 event on updates/*.npz.

    This function is invoked each time a worker uploads a .npz model
    file to the local-bucket. You need to:

    1. Parse the S3 event to get bucket name and object key
    2. Extract round_id from the key
    3. List all .npz files for this round to check if all clients reported
    4. If not all clients → return early
    5. If all clients reported → aggregate:
       a. Download each client's .npz model weights
       b. Call federated_average() to get the aggregated model
          (use equal weighting: 1 per client)
       c. Upload aggregated model to global-bucket
       d. Evaluate on test set
       e. Write metrics/round_{R}.json to global-bucket

    Args:
        event: S3 event dict (see S3 EVENT FORMAT in docstring above)
        context: Lambda context object (not used)

    Returns:
        dict with statusCode and body
    """
    num_clients = int(os.getenv("NUM_CLIENTS", "10"))
    total_rounds = int(os.getenv("TOTAL_ROUNDS", "5"))
    record = event["Records"][0]
    local_bucket = record["s3"]["bucket"]["name"]
    key = unquote_plus(record["s3"]["object"]["key"])

    round_id, _ = parse_round_and_worker(key)
    if not local_bucket.endswith("-local-bucket"):
        raise ValueError(f"Unexpected local bucket name: {local_bucket}")

    global_bucket = local_bucket.replace("-local-bucket", "-global-bucket")

    next_global_key = f"{MODELS_PREFIX}global_model_round_{round_id + 1}.npz"
    metrics_key = f"{METRICS_PREFIX}round_{round_id}.json"

    if s3_key_exists(global_bucket, next_global_key) and s3_key_exists(global_bucket, metrics_key):
        logger.info(f"Round {round_id} already aggregated" )
        return {
            "statusCode": 200,
            "body": json.dumps({"message": f"Round {round_id} already done"})
        }

    worker_to_key = list_round_updates(local_bucket, round_id)
    logger.info(f"Round {round_id}: found {len(worker_to_key)}/{num_clients} local models")

    if len(worker_to_key) < num_clients:
        return {
            "statusCode": 202,
            "body": json.dumps({"message": f"Waiting for more updates for round {round_id}"})
        }

    client_updates = []
    for worker_id in sorted(worker_to_key):
        update_key = worker_to_key[worker_id]
        resp = s3_client.get_object(Bucket=local_bucket, Key=update_key)
        local_sd = load_npz(resp["Body"].read())
        client_updates.append((local_sd, 1))
    
    global_sd = federated_average(client_updates)

    s3_client.put_object(
        Bucket=global_bucket,
        Key=next_global_key,
        Body=save_npz(global_sd),
        ContentType="application/octet-stream",
    )

    test_images, test_labels = load_test_data(global_bucket)
    eval_result = evaluate_model(global_sd, test_images, test_labels)

    metrics_payload = {
        "round": round_id,
        "accuracy": eval_result["accuracy"],
        "loss": eval_result["loss"],
    }

    s3_client.put_object(
        Bucket=global_bucket,
        Key=metrics_key,
        Body=json.dumps(metrics_payload).encode("utf-8"),
        ContentType="application/json",
    )

    if round_id + 1 < total_rounds:
        publish_next_round(
            round_number = round_id + 1,
            total_rounds = total_rounds,
        )
    
    logger.info(
        f"Round {round_id} aggregated -> {next_global_key}, "
        f"accuracy={metrics_payload['accuracy']:.4f}, "
        f"loss={metrics_payload['loss']:.4f}"
    )

    return {
        "statusCode": 200,
        "body": json.dumps({
            "message": f"Aggregated round {round_id}",
            "next_global_key": next_global_key,
            "metrics_key": metrics_key,
            "accuracy": metrics_payload["accuracy"],
            "loss": metrics_payload["loss"],
        })
    }