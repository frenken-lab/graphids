# Python, PyTorch and Mamba runtime

`pyproject.toml` declares the supported runtime; `uv.lock` records its resolved
packages. The active event model uses PyTorch and optional Mamba CUDA extensions.

| Component | Checked-in requirement |
| --- | --- |
| Python | 3.12 (`>=3.12,<3.13`) |
| PyTorch | `>=2.8.0,<2.9` |
| Lightning | `>=2.6` |
| Official Mamba | Git revision `10b5d6358f27966f6a40e4bf0baa17a460688128` |
| Causal convolution | `causal-conv1d==1.6.1` |
| Transformers for Mamba | `>=4.41,<5` |
| Histogram comparison | Optional `scikit-learn==1.8.0` |

Install the CPU development dependencies from the repository root:

```bash
uv sync --extra dev
```

For official-backend training, install the Mamba extra in the compute environment
inside an allocation. Add the comparison extra for histogram studies:

```bash
uv sync --extra dev --extra mamba --extra comparison
```

The Mamba extra includes its build tools. `scripts/slurm/_preamble.sh` loads
Python 3.12 and activates the project `.venv`; job preparation can explicitly
request CUDA modules through `build_experiment_job(..., modules=[...])`.
Keep frozen experiment runtimes unchanged and verify dependency changes in an
isolated environment.

`graphids.runtime_checks.assert_mamba_backend` checks for the selective-scan CUDA
extension and callable causal convolution before official-backend execution.
Missing extensions fail explicitly. `backend: reference` selects the diagnostic
implementation for bounded CPU checks. Runtime/backend and numerical checks
belong inside Slurm allocations on the lab HPC.
