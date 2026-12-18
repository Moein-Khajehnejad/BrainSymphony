<div align="center">

# BrainSymphony

**Modular representations for functional signals and structural graphs.**

fMRI · Signed graph attention · ROI-wise Perceiver · Adaptive fusion

[Quick start](#quick-start) · [Train](#train-from-scratch) · [Checkpoints](#checkpoints) · [API](#python-api)

<img src="assets/architecture.gif" width="680" alt="Step-by-step animation of inputs, masking, projection, positional encoding, representations and reconstruction across the model">

</div>

BrainSymphony supports functional-only, structural-only and paired multimodal workflows. Each branch produces ROI embeddings; a scalar gate per ROI combines the two modalities when both are present.

## Quick start

Python **3.10+** and PyTorch **2.2+** are required. From the repository root:

```bash
pip install -e .
python scripts/apply.py --help
python scripts/train.py --help
```

Supply your own batch factory as an importable `module:function`. It must return a **fresh iterable** on each call. Each item is a dictionary of prepared tensors:

| Key | Shape | Use |
|---|---|---|
| `fmri` | `(B, R, T)` | Functional branch |
| `adjacency` | `(B, R, R)` | Structural branch |
| `gradient_maps` | `(R, K)` or `(B, R, K)` | Optional gradient/mixed-position inference |

Use finite floating-point signals and adjacency values. Undirected graphs must be symmetric; diagonal entries are retained. Keep ROI order, temporal layout and numerical scaling consistent across training and inference. Input preparation and batch iteration remain under your control; the package performs no preprocessing.

```python
# Interface to implement in your own importable module.
def batches():
    for prepared_batch in your_application_iterator():
        yield prepared_batch
```

Apply the bundled model:

```bash
python scripts/apply.py \
  --checkpoint checkpoints/v0/brainsymphony.pt \
  --batches my_batches:batches --output outputs/embeddings \
  --reconstruct --attention
```

Outputs are saved separately for each batch. They include `roi_embeddings`, their mean-pooled `embedding`, requested reconstructions and attention, and gates when both modalities are used.

## Train from scratch

```bash
python scripts/train.py \
  --batches my_batches:batches --modality fmri \
  --num-rois 450 --time-steps 200 --positions learnable \
  --epochs 100 --steps-per-epoch 100 --output runs/functional
```

Choose `fmri`, `structural` or `multimodal`. Functional training proceeds through temporal, spatial, context and Perceiver stages; structural training uses masked edge reconstruction. In the Perceiver stage, the three pretrained encoders remain frozen. Select individual stages with `--stages temporal,spatial,context,perceiver` or `--stages structural`. Architecture JSON is supported through `--config`.

Multimodal pretraining learns the functional and structural branches independently. The scalar-per-ROI fusion module is available through the Python API; 

Training saves `model.pt` and a loss history. Epoch counts are per stage. Supply the actual batch count with `--steps-per-epoch` if your iterable has no length; the value `100` above is an example.

Default functional pretraining uses AdamW with learning rate `1e-4`, betas `(0.9, 0.95)`, weight decay `0.01` on eligible weights, and batch-stepped cosine decay after 10 warmup epochs. Epoch limits are 500 for the spatial, temporal and Perceiver stages and 300 for the context stage. Structural pretraining uses AdamW with learning rate `1e-3`, weight decay `1e-4`, 20% edge masking and a 2000-epoch limit. Its OneCycleLR schedule is configured using the batch count and advanced once per epoch. CLI flags explicitly override these defaults. The scripts do not create evaluation partitions or select a best checkpoint; evaluation and model selection belong to your application.

## Spatial positions

| Option | Description |
|---|---|
| `learnable` **(default)** | Shared learned ROI positions; fastest option |
| `gradient` | Projected functional-gradient coordinates |
| `mixed` | MLP fusion of gradient coordinates and learned positions |


Gradient modes compute normalized-angle spectral coordinates from the observed input and align them by orthogonal Procrustes to a deterministic cosine reference. Hidden reconstruction values are excluded before coordinates are calculated. Gradient extraction uses eigendecomposition and does not propagate gradients through that calculation. 

For a model trained with gradient or mixed positions, supply your own aligned coordinates with `model(fmri=prepared_fmri, gradient_maps=prepared_gradients)`. A shared `(R, K)` map is broadcast across the batch; `(B, R, K)` supplies one map per recording. Match the model's gradient count, ROI order and coordinate convention. Omitting the maps retains internal gradient computation. External maps are supported in unmasked inference only; omit them during masked pretraining so coordinates are computed from observed values. The bundled `v0` uses learnable positions and does not accept gradient maps.

## Graph attention options

`first_hop` is the default and the mode used by `v0`. Optional `multi_hop` attention combines adjacency powers; `diffusion` uses a degree-normalized finite diffusion series. All graph weights are computed after edge masking.

```python
from brainsymphony import BrainSymphony, default_config

config = default_config(modality="structural", graph_attention="multi_hop")
config["graph"]["max_hops"] = 2
model = BrainSymphony(config)
```

For scratch training, select `--attention-type first_hop`, `multi_hop` or `diffusion`. Optional controls are `--max-hops` (default `2`) and `--diffusion-theta` (default `0.1`; diffusion uses powers 1--9 plus the identity). Architecture JSON and loaded checkpoint configurations take precedence over these CLI options.

[Static architecture](assets/architecture.png)

## Checkpoints

| Version | Branch | Positions | Input | ROI embedding |
|---|---|---|---|---|
| [`v0`](checkpoints/v0/manifest.json) | Functional | Learnable | `(B, 450, 200)` | `(B, 450, 128)` |
| [`v0`](checkpoints/v0/manifest.json) | Structural | Learnable | `(B, 450, 450)` | `(B, 450, 128)` |

`v0` includes the temporal, spatial, context, Perceiver and structural weights, with reconstruction decoders. Its pretrained branches are applied independently: supply `fmri` or `adjacency` in each call. Checkpoints contain architecture settings and model tensors only. Each release has its own directory and checksum manifest; future versions can be selected by checkpoint path.

## Python API

```python
import torch
from brainsymphony import load_checkpoint

model = load_checkpoint("checkpoints/v0/brainsymphony.pt", device="cpu")
with torch.inference_mode():
    result = model(fmri=prepared_fmri, reconstruct=False)
roi_embeddings = result["roi_embeddings"]
subject_embedding = result["embedding"]

with torch.inference_mode():
    structural_result = model(adjacency=prepared_adjacency, reconstruct=False)
structural_embeddings = structural_result["roi_embeddings"]
```

To construct a new model, use `BrainSymphony(default_config(...))`. The model accepts `fmri`, `adjacency`, or both according to its enabled branches. Use `pretraining_loss(batch, stage)` with ordinary PyTorch optimization for self-supervised training.

## Development

```bash
pip install -e '.[dev]'
pytest -q
```

Tests cover training gradients, positional modes, masked-input invariance, multimodal fusion and checkpoint round trips.



## Contact

For questions, requests, feedback or suggestions, or help applying BrainSymphony to your own data, please contact [Moein Khajehnejad](mailto:moein.khajehnejad@monash.edu).
