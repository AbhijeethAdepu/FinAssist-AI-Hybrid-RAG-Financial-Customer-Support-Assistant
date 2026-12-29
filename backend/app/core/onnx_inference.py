
from functools import lru_cache

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer


MODEL_FILENAME = "onnx/model.onnx"
TOKENIZER_FILENAME = "tokenizer.json"
MAX_SEQUENCE_LENGTH = 512

MODEL_REVISIONS = {
    "BAAI/bge-small-en-v1.5":
        "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    "cross-encoder/ms-marco-MiniLM-L-6-v2":
        "233902d25c440f23af6f7d6e94d2946bac0bee0a",
}


@lru_cache(maxsize=2)
def load_onnx_model(
    model_name: str,
    max_length: int = MAX_SEQUENCE_LENGTH,
):
    revision = MODEL_REVISIONS.get(model_name)

    model_path = hf_hub_download(
        repo_id=model_name,
        filename=MODEL_FILENAME,
        revision=revision,
    )

    tokenizer_path = hf_hub_download(
        repo_id=model_name,
        filename=TOKENIZER_FILENAME,
        revision=revision,
    )

    tokenizer = Tokenizer.from_file(tokenizer_path)

    tokenizer.enable_truncation(
        max_length=max_length,
        strategy="longest_first",
    )

    pad_id = tokenizer.token_to_id("[PAD]")

    if pad_id is None:
        raise ValueError(
            f"Padding token missing for {model_name}"
        )

    tokenizer.enable_padding(
        direction="right",
        pad_id=pad_id,
        pad_type_id=0,
        pad_token="[PAD]",
    )

    options = ort.SessionOptions()

    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1

    options.execution_mode = (
        ort.ExecutionMode.ORT_SEQUENTIAL
    )

    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    session = ort.InferenceSession(
        model_path,
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    return tokenizer, session


def run_onnx_inference(
    model_name: str,
    texts: list[str] | list[tuple[str, str]],
    max_length: int = MAX_SEQUENCE_LENGTH,
) -> np.ndarray:

    if not texts:
        raise ValueError("Inference inputs cannot be empty.")

    tokenizer, session = load_onnx_model(
        model_name,
        max_length,
    )

    encodings = tokenizer.encode_batch(texts)

    inputs = {
        "input_ids": np.asarray(
            [item.ids for item in encodings],
            dtype=np.int64,
        ),
        "attention_mask": np.asarray(
            [item.attention_mask for item in encodings],
            dtype=np.int64,
        ),
        "token_type_ids": np.asarray(
            [item.type_ids for item in encodings],
            dtype=np.int64,
        ),
    }

    required_inputs = {
        item.name for item in session.get_inputs()
    }

    model_inputs = {
        name: value
        for name, value in inputs.items()
        if name in required_inputs
    }

    outputs = session.run(None, model_inputs)

    return outputs[0]
