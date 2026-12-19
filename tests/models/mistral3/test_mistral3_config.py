# Copyright 2026 Google LLC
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
"""The Mistral 3 config hook that vLLM runs while it builds `VllmConfig`."""

from types import SimpleNamespace

import pytest
import vllm.model_executor.models.config as models_config_mod
from vllm.config import VllmConfig

from vllm_torchtpu.compilation import compile_options
from vllm_torchtpu.models.mistral3 import register
from vllm_torchtpu.worker import cpu_pinning


def _vllm_config(additional_config: dict) -> SimpleNamespace:
    return SimpleNamespace(
        additional_config=additional_config,
        model_config=SimpleNamespace(
            architecture="Mistral3ForConditionalGeneration",
            config_updated=False,
            is_hybrid=False,
            convert_type="none",
        ),
    )


@pytest.fixture
def registered(monkeypatch):
    monkeypatch.setattr(
        models_config_mod,
        "MODELS_CONFIG_MAP",
        dict(models_config_mod.MODELS_CONFIG_MAP),
    )
    register()


@pytest.mark.usefixtures("registered")
def test_hook_turns_on_cpu_pinning():
    vllm_config = _vllm_config({})

    VllmConfig.try_verify_and_update_config(vllm_config)

    assert cpu_pinning.enabled(vllm_config) is True
    opts = compile_options.get(vllm_config)
    assert opts.fast_compiled_call is True
    assert opts.prefill_nd_hier_dual_sc_rs is True
    assert opts.prefill_fusions_buffering_level == 3


@pytest.mark.usefixtures("registered")
def test_hook_keeps_the_users_values():
    vllm_config = _vllm_config(
        {
            cpu_pinning.KEY: False,
            compile_options.SECTION: {
                "fast_compiled_call": False,
                "prefill_nd_hier_dual_sc_rs": False,
                "prefill_fusions_buffering_level": 0,
            },
        }
    )

    VllmConfig.try_verify_and_update_config(vllm_config)

    assert cpu_pinning.enabled(vllm_config) is False
    opts = compile_options.get(vllm_config)
    assert opts.fast_compiled_call is False
    assert opts.prefill_nd_hier_dual_sc_rs is False
    assert opts.prefill_fusions_buffering_level == 0


@pytest.mark.usefixtures("registered")
def test_hook_populates_empty_tpu_compile_section():
    vllm_config = _vllm_config({compile_options.SECTION: {}})

    VllmConfig.try_verify_and_update_config(vllm_config)

    opts = compile_options.get(vllm_config)
    assert opts.fast_compiled_call is True
    assert opts.prefill_nd_hier_dual_sc_rs is True
    assert opts.prefill_fusions_buffering_level == 3


@pytest.mark.usefixtures("registered")
def test_hook_leaves_malformed_tpu_compile_section_for_validation():
    vllm_config = _vllm_config({compile_options.SECTION: "on"})

    VllmConfig.try_verify_and_update_config(vllm_config)

    with pytest.raises(ValueError, match="must be a JSON object"):
        compile_options.get(vllm_config)
