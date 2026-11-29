# SRTrans

## Dependencies

The historical training environment used Python 3.7.15, PyTorch 1.12.1, torchvision 0.13.1 and CUDA 11.3 on an NVIDIA GeForce RTX 4090. 

```bash
conda create -n srtrans python=3.8 -y
conda activate srtrans

# Install the CUDA build first; choose a build compatible with your machine.
pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
pip install -r requirements.txt
```

## LOCDD data preparation

Obtain LOCDD from its [dataset repository](https://github.com/ZeyuZang/Large-scale-Occluded-Cloud-Detection-Dataset). 

## Train

Run commands from this repository's root directory:

```bash
python train.py \
  --data-root /path/to/LOCDD \
  --output-dir outputs/locdd_seed1234 \
  --device cuda:0
```

To retain an additional checkpoint every ten epochs:

```bash
python train.py \
  --data-root /path/to/LOCDD \
  --output-dir outputs/locdd_seed1234_keep10 \
  --save-every 10
```

## Outputs

```text
outputs/locdd_seed1234/
├── run.json            # Arguments, model settings and training sample order
├── history.json        # Epoch loss, loss components, learning rate and duration
├── last.pt             # Latest complete training state
└── epoch_010.pt        # Created only when --save-every is enabled
```

Resume an interrupted run into a **new output directory**, preserving the original run:

```bash
python train.py \
  --data-root /path/to/LOCDD \
  --output-dir outputs/locdd_seed1234_resumed \
  --resume outputs/locdd_seed1234/last.pt
```

## Acknowledgements

The implementation reuses components from [Swin Transformer](https://github.com/microsoft/Swin-Transformer).
