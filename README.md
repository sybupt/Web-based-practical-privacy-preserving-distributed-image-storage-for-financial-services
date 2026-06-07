# Web-based-practical-privacy-preserving-distributed-image-storage-for-financial-services

## ⚙️ Installation
### Prerequisites
- Linux
- NVIDIA GeForce RTX 4090 + CUDA 12.1 + cuDNN 8.9.0
- Python 3
### Clone repository
```bash
git clone https://github.com/sybupt/Web-based-practical-privacy-preserving-distributed-image-storage-for-financial-services.git

```


## 🚀 Quick Start

python /root/lanyun-tmp/BlockShuffle/Model/dcgan_shuffle.py --dataset='cifar10' --n_epochs=400 --channels=3

# mnist
python /root/lanyun-tmp/BlockShuffle/Model/vae__shuffle.py  --channels=1 --latent_dim=128 --epochs=200

python /root/lanyun-tmp/BlockShuffle/Model/ddpm_shuffle.py --state 'train' --dataset 'mnist' --channel_in 1

# cifar10
python /root/lanyun-tmp/BlockShuffle/Model/vae__shuffle.py  --channels=3 --latent_dim=128 --epochs=400 --dataset=cifar10

python /root/lanyun-tmp/BlockShuffle/Model/vae.py  --channels=3 --latent_dim=128 --epochs=200 --dataset='cifar10'
    
