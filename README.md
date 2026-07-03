# MFFNet

MFFNet is a dual-modal object detection model configuration for the multimodal Ultralytics fork used in this repository.

The public module names are:

- `LSFD`, renamed from the original `DRFD`
- `MFAB`, renamed from the original `C3k2_FMB`
- `MDCB`, renamed from the original `MRCB`

## Run After Git Clone

Clone the repository and enter it:

```bash
git clone <your-repository-url>
cd <your-repository-name>
```

Create and activate a Python environment, then install the project dependencies. For example:

```bash
conda create -n mffnet python=3.11 -y
conda activate mffnet
pip install -r requirements.txt
```

Install PyTorch according to your CUDA/CPU environment from the official PyTorch command selector:

```bash
pip install torch torchvision torchaudio
```

Register MFFNet into the local Ultralytics source tree:

```bash
python MFFNet/install.py --ultralytics ultralytics
```

This command copies:

- `MFFNet/MFFNet.yaml` to `ultralytics/cfg/models/mm/MFFNet.yaml`
- `MFFNet/mffnet_modules.py` to `ultralytics/nn/modules/mffnet.py`

It also patches the Ultralytics model parser so `LSFD`, `MFAB`, and `MDCB` can be read from the YAML file.

## Quick Check

Run this command from the repository root:

```bash
python -c "from ultralytics import YOLOMM; model = YOLOMM('ultralytics/cfg/models/mm/MFFNet.yaml'); print('MFFNet loaded')"
```

## Train

Use your multimodal dataset YAML and train with the registered model file:

```bash
yolo task=detect mode=train model=ultralytics/cfg/models/mm/MFFNet.yaml data=path/to/your_dataset.yaml imgsz=640 epochs=100
```

If your project uses a custom Python training script, set the model path to:

```text
ultralytics/cfg/models/mm/MFFNet.yaml
```

## Notes

- This folder is portable. You can copy the whole `MFFNet` folder into another clone of the same multimodal Ultralytics fork and run `python MFFNet/install.py --ultralytics ultralytics`.
- This model requires the multimodal fork, not a clean upstream Ultralytics install, because the YAML also uses `ChannelGate`, `ConvMixFusion`, `CoordAtt`, `Detect_LSCD`, and the `RGB`/`X` router syntax.
- The installer creates `.mffnet.bak` backups for source files before patching them.
