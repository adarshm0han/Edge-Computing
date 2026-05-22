"""
LeNet-5 Classifier for Federated Learning on MNIST.

USE THIS FILE IN YOUR WORKER (EC2 instances — PyTorch available).

This file provides:
  - LeNet5 model class (PyTorch)
  - Serialization helpers: state_dict <-> .npz bytes
  - Model creation and loading utilities

"""

import io
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
import os
import time
import json
import csv
import boto3
from botocore.exceptions import ClientError
from PIL import Image
from torch.utils.data import Dataset, DataLoader

NUM_CLASSES = 10


class LeNet5(nn.Module):
    """LeNet-5 for MNIST classification.

    Input:  (batch, 1, 28, 28)
    Output: (batch, 10)
    """

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, 5, padding=2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def create_model(num_classes=NUM_CLASSES):
    """Create a fresh LeNet-5 model with random weights."""
    return LeNet5(num_classes=num_classes)


def load_model(state_dict, num_classes=NUM_CLASSES):
    """Create a LeNet-5 model and load the given state_dict.

    Args:
        state_dict: OrderedDict of PyTorch tensors (from deserialize_state_dict).
        num_classes: Number of output classes (default 10).

    Returns:
        LeNet5 model with loaded weights, ready for training or inference.
    """
    model = LeNet5(num_classes=num_classes)
    model.load_state_dict(state_dict)
    return model


def serialize_state_dict(state_dict):
    """Convert a PyTorch state_dict to .npz bytes for S3 upload.

    Args:
        state_dict: OrderedDict from model.state_dict()
                    (keys are layer names, values are torch.Tensor)

    Returns:
        bytes — the .npz archive contents, ready for s3.put_object(Body=...)

    Example:
        sd = model.state_dict()
        data = serialize_state_dict(sd)
        s3.put_object(Bucket=bucket, Key="models/global_model_round_0.npz", Body=data)
    """
    buf = io.BytesIO()
    np.savez(buf, **{k: v.cpu().numpy() for k, v in state_dict.items()})
    return buf.getvalue()


def deserialize_state_dict(data):
    """Convert .npz bytes from S3 to a PyTorch state_dict.

    Args:
        data: bytes — raw .npz file content from s3.get_object()["Body"].read()

    Returns:
        OrderedDict of torch.Tensor — ready for model.load_state_dict() or load_model()

    Example:
        resp = s3.get_object(Bucket=bucket, Key="models/global_model_round_0.npz")
        sd = deserialize_state_dict(resp["Body"].read())
        model = load_model(sd)
    """
    npz = np.load(io.BytesIO(data))
    return OrderedDict({k: torch.from_numpy(npz[k]) for k in npz.files})


# ============================================================================
# TODO: Implement your worker below
# ============================================================================
import threading
import traceback
from awsiot.greengrasscoreipc.clientv2 import GreengrassCoreIPCClientV2

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081

GLOBAL_BUCKET = "1233380241-global-bucket"
LOCAL_BUCKET = "1233380241-local-bucket"
ROUND_TOPIC = "fl/1233380241/next-round"

TOTAL_ROUNDS = int(os.getenv("TOTAL_ROUNDS", "5"))
LOCAL_EPOCHS = int(os.getenv("LOCAL_EPOCHS", "5"))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "0.001"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "128"))
PARTITION_ID = int(os.getenv("PARTITION_ID", "0"))

s3_client = boto3.client("s3", region_name="us-west-2")

_round_lock = threading.Lock()
_processed_rounds = set()

def resolve_data_root():
	candidates = [
		"/home/ubuntu/fl-client/data_cache"
	]
	for path in candidates:
		if os.path.isdir(path):
			return path
	raise FileNotFoundError("Could not find local MNST data_c")

class LocalMNISTDataset(Dataset):
	def __init__(self, partition_dir, labels_csv):
		self.samples = []
		labels={}
		with open(labels_csv, "r", newline="") as f:
			reader = csv.reader(f)
			next(reader, None)
			for row in reader:
				if not row:
					continue
				filename=row[0].strip()
				label = int(row[-1])
				labels[filename] = label
		for filename in sorted(os.listdir(partition_dir)):
			if filename.endswith(".png") and filename in labels:
				self.samples.append((os.path.join(partition_dir, filename), labels[filename]))

		if not self.samples:
			raise RuntimeError(f"No training samples found in {partition_dir}")

	def __len__(self):
		return len(self.samples)
	# def
	def __getitem__(self,idx):
		img_path, label = self.samples[idx]
		img = Image.open(img_path).convert("L").resize((28,28))
		arr = np.array(img, dtype=np.float32) / 255.0
		arr = (arr - MNIST_MEAN) / MNIST_STD
		tensor = torch.from_numpy(arr).unsqueeze(0)
		return tensor, label

def s3_key_exists(s3_client, bucket, key):
	try:
		s3_client.head_object(Bucket=bucket, Key=key)
		return True
	except ClientError as e:
		code = e.response["Error"].get("Code", "")
		if code in ("404", "NoSuchKey", "NotFound"):
			return False
		raise

def train_local(model, dataloader, lr, epochs):
	device = torch.device("cpu")
	model.to(device)
	model.train()
	criterion = nn.CrossEntropyLoss()
	optimizer = torch.optim.Adam(model.parameters(), lr=lr)
	total_loss = 0.0
	total_correct = 0
	total_seen = 0
	
	for _ in range(epochs):
		for images, labels in dataloader:
			images = images.to(device)
			labels = labels.to(device)
			
			optimizer.zero_grad()
			logits = model(images)
			loss = criterion(logits, labels)
			loss.backward()
			optimizer.step()

			batch_size = labels.size(0)
			total_seen += batch_size
			total_loss += loss.item() * batch_size
			total_correct += (logits.argmax(dim=1) == labels).sum().item()
	return{
		"train_loss": total_loss / total_seen,
		"train_accuracy": total_correct / total_seen,
		"num_samples": len(dataloader.dataset),
	}

def run_round(round_id, dataloader):
	if round_id < 0 or round_id >= TOTAL_ROUNDS:
		print(f"[worker-{PARTITION_ID}] ignoring invalid round {round_id}", flush = True)
		return
	with _round_lock:
		if round_id in _processed_rounds:
			print(f"[worker-{PARTITION_ID}] round {round_id} already processed, skipping", flush = True)
			return
		global_key = f"models/global_model_round_{round_id}.npz"
		update_key = f"updates/local_model_round_{round_id}_worker_{PARTITION_ID}.npz"

		if s3_key_exists(s3_client, LOCAL_BUCKET, update_key):
			print(f"[worker-{PARTITION_ID}] {update_key} already exists in S3, skipping", flush=True)
			_processed_rounds.add(round_id)
			return
		print(f"worker-{PARTITION_ID} starting round {round_id}", flush=True)

		resp = s3_client.get_object(Bucket=GLOBAL_BUCKET, Key=global_key)
		global_state_dict = deserialize_state_dict(resp["Body"].read())
		model = load_model(global_state_dict)

		metrics = train_local(model, dataloader, lr=LEARNING_RATE, epochs=LOCAL_EPOCHS)

		body = serialize_state_dict(model.state_dict())
		s3_client.put_object(
			Bucket=LOCAL_BUCKET,
			Key=update_key,
			Body=body,
			ContentType="application/octet-stream",
		)

		_processed_rounds.add(round_id)

		print(
			f"[worker-{PARTITION_ID}] round={round_id} "
			f"loss={metrics['train_loss']:.4f} "
			f"acc={metrics['train_accuracy']:.4f} "
			f"uploaded={update_key}",
			flush=True
		)

def worker_main():
	data_root = resolve_data_root()
	partition_dir = os.path.join(data_root, f"client-{PARTITION_ID}")
	labels_csv = os.path.join(data_root, "labels.csv")

	dataset = LocalMNISTDataset(partition_dir, labels_csv)
	dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

	print(
		f"[worker-{PARTITION_ID}] booting. "
		f"topic={ROUND_TOPIC}, data_root={data_root}, samples={len(dataset)}",
		flush = True
	)

	ipc_client = GreengrassCoreIPCClientV2()

	def on_stream_event(event):
		try:
			payload = json.loads(event.message.payload.decode("utf-8"))
			print(f"[worker-{PARTITION_ID}] received MQTT payload: {payload}", flush=True)
			round_id = int(payload["round_number"])

			threading.Thread(
				target=run_round,
				args=(round_id, dataloader),
				daemon=True,
			).start()
		except Exception:
			print(f"[worker-{PARTITION_ID}] error while processing MQTT message", flush=True)
			traceback.print_exc()
	def on_stream_error(error):
		print(f"[worker-{PARTITION_ID}] MQTT stream error: {error}", flush=True)
		return False
	def on_stream_closed():
		print(f"[worker-{PARTITION_ID}] MQTT stream closed", flush=True)

	_, operation = ipc_client.subscribe_to_iot_core(
		topic_name=ROUND_TOPIC,
		qos="1",
		on_stream_event=on_stream_event,
		on_stream_error=on_stream_error,
		on_stream_closed=on_stream_closed,
	)

	print(f"[worker-{PARTITION_ID}] subscribed to {ROUND_TOPIC}", flush=True)

	try:
		while True:
			time.sleep(60)
	finally:
		operation.close()
		ipc_client.close()

if __name__ == "__main__":
    worker_main()

