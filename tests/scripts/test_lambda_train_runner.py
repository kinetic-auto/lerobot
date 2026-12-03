# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib.util
from pathlib import Path

from lerobot.configs.lambda_train import load_lambda_train_spec, models_s3_uri

_REPO = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO / ".github" / "scripts" / "lambda_train_runner.py"
_CONFIG = _REPO / ".github" / "train" / "act-chunk100.yaml"


def _runner():
    spec = importlib.util.spec_from_file_location("lambda_train_runner", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_runner_spec_matches_the_lambda_loader():
    runner = _runner()
    fields = runner.load_runner_spec(_CONFIG)
    spec = load_lambda_train_spec(_CONFIG)

    assert fields["JOB_NAME"] == "act-chunk100"
    assert fields["POLICY_TYPE"] == "act"
    assert fields["DATASET_S3"] == spec.dataset_s3
    assert fields["DATASET_ROOT"] == "/data/datasets/v3.2.0"
    assert fields["DATASET_NAME"] == "v3.2.0"
    assert fields["MODELS_S3"] == models_s3_uri(spec, fields["RUN_STAMP"], fields["JOB_NAME"])


def test_setup_status_keeps_the_ref_between_status_and_detail():
    runner = _runner()
    text, blocks = runner.build_setup_status_message(
        "running",
        "resolving a 1-GPU instance",
        resolved_ref="feat/tensorboard-training",
    )

    assert text == (
        ":hammer_and_wrench: setup running  |  feat/tensorboard-training  |  resolving a 1-GPU instance"
    )
    assert blocks[0]["text"]["text"] == f"*{text}*"
