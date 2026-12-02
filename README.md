# HW4 starter files

The handout is the specification.

## Setup

In a fresh Python 3.12 environment (venv, conda, uv, ...; 3.12 is the autograder's version), from this folder:

```bash
pip install -r requirements.txt   # or: uv pip install -r requirements.txt
pytest public_tests -v
```

On Colab, keep the preinstalled torch / torchvision and install only the rest:

```bash
pip install timm==1.0.31 transformers==5.22.1 datasets==5.1.0 huggingface_hub==2.4.0 safetensors==0.8.0 pytest==9.2.0
```

(pip may warn that Colab's cudf wants an older pyarrow. That's harmless; this homework doesn't use cudf.)

## Files

| file | contents |
|---|---|
| `lora.py`, `vlm.py` | the interfaces to implement; their docstrings are the contract the tests check |
| `model_config_template.json` | an example `model_config.json` (Run 6) |
| `requirements.txt` | the autograder's package versions |
| `public_tests/` | CPU tests; run `pytest public_tests -v` from this folder |

The smoke tests in `public_tests/test_smoke.py` run once `model_config.json` and your two `.safetensors` files are
in this folder: the same checks and `load_model` + `predict` call as the autograder's smoke test.
# VLM-LoRA-ScienceQA
