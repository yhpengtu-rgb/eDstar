

## ⚙️ Installation

Download the codes:

```bash
  git https://github.com/fudan-generative-vision/Dstar.git
  cd Dstar
```

Create conda environment:
```bash
conda env create -f environment.yml
conda activate nemo
```

Download pretrained weights
```bash
huggingface-cli download cbyzju/Dstar-VL-B4-Mask-4B-Instruct --local-dir pretrained_models/Dstar/Dstar-VL-B4-Mask-4B-Instruct --repo-type model
```

## 🎮 Run Inference
```bash
python inference.py
```

## Training

### Prepare data for training

On the way

### Download training dataset
```bash
modelscope download cbyzju/mixed-8192-b4-tiny --local_dir datasets/mixed-8192-b4-tiny
```

### Training
```bash
bash scripts/qwen3_vl_b4_mask_4b_instruct.sh
```

### Evaluation
```bash
cd eval/lmms-eval
bash examples/models/qwen3vl_block.sh
```