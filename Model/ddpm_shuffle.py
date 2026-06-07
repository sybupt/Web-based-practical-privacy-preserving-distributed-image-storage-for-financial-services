
import os
from typing import Dict

import torch
import torch.optim as optim
   
import math
import torch
import numpy as np
import argparse
import json
from torch import nn
from torch.nn import init
from torch.nn import functional as F
from tqdm import tqdm
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
from torchvision.utils import save_image
from torch.optim.lr_scheduler import _LRScheduler
from chaotic import ChaoticBlockDataset

class GradualWarmupScheduler(_LRScheduler):
    def __init__(self, optimizer, multiplier, warm_epoch, after_scheduler=None):
        self.multiplier = multiplier
        self.total_epoch = warm_epoch
        self.after_scheduler = after_scheduler
        self.finished = False
        self.last_epoch = None
        self.base_lrs = None
        super().__init__(optimizer)

    def get_lr(self):
        if self.last_epoch > self.total_epoch:
            if self.after_scheduler:
                if not self.finished:
                    self.after_scheduler.base_lrs = [base_lr * self.multiplier for base_lr in self.base_lrs]
                    self.finished = True
                return self.after_scheduler.get_lr()
            return [base_lr * self.multiplier for base_lr in self.base_lrs]
        return [base_lr * ((self.multiplier - 1.) * self.last_epoch / self.total_epoch + 1.) for base_lr in self.base_lrs]


    def step(self, epoch=None, metrics=None):
        if self.finished and self.after_scheduler:
            if epoch is None:
                self.after_scheduler.step(None)
            else:
                self.after_scheduler.step(epoch - self.total_epoch)
        else:
            return super(GradualWarmupScheduler, self).step(epoch)

def extract(v, t, x_shape):
    """
    Extract some coefficients at specified timesteps, then reshape to
    [batch_size, 1, 1, 1, 1, ...] for broadcasting purposes.
    """
    device = t.device
    out = torch.gather(v, index=t, dim=0).float().to(device)
    return out.view([t.shape[0]] + [1] * (len(x_shape) - 1))

class GaussianDiffusionTrainer(nn.Module):
    def __init__(self, model, beta_1, beta_T, T):
        super().__init__()

        self.model = model
        self.T = T

        self.register_buffer(
            'betas', torch.linspace(beta_1, beta_T, T).double())
        alphas = 1. - self.betas
        alphas_bar = torch.cumprod(alphas, dim=0)

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.register_buffer(
            'sqrt_alphas_bar', torch.sqrt(alphas_bar))
        self.register_buffer(
            'sqrt_one_minus_alphas_bar', torch.sqrt(1. - alphas_bar))

    def forward(self, x_0, pos_enc):
        """
        Algorithm 1.
        """
        t = torch.randint(self.T, size=(x_0.shape[0], ), device=x_0.device)
        noise = torch.randn_like(x_0)
        x_t = (
            extract(self.sqrt_alphas_bar, t, x_0.shape) * x_0 +
            extract(self.sqrt_one_minus_alphas_bar, t, x_0.shape) * noise)
        loss = F.mse_loss(self.model(x_t, t, pos_enc), noise, reduction='none')
        return loss

class GaussianDiffusionSampler(nn.Module):
    def __init__(self, model, beta_1, beta_T, T):
        super().__init__()

        self.model = model
        self.T = T

        self.register_buffer('betas', torch.linspace(beta_1, beta_T, T).double())
        alphas = 1. - self.betas
        alphas_bar = torch.cumprod(alphas, dim=0)
        alphas_bar_prev = F.pad(alphas_bar, [1, 0], value=1)[:T]

        self.register_buffer('coeff1', torch.sqrt(1. / alphas))
        self.register_buffer('coeff2', self.coeff1 * (1. - alphas) / torch.sqrt(1. - alphas_bar))

        self.register_buffer('posterior_var', self.betas * (1. - alphas_bar_prev) / (1. - alphas_bar))

    def predict_xt_prev_mean_from_eps(self, x_t, t, eps):
        assert x_t.shape == eps.shape
        return (
            extract(self.coeff1, t, x_t.shape) * x_t -
            extract(self.coeff2, t, x_t.shape) * eps
        )

    def p_mean_variance(self, x_t, t, pos_enc):
        # below: only log_variance is used in the KL computations
        var = torch.cat([self.posterior_var[1:2], self.betas[1:]])
        var = extract(var, t, x_t.shape)

        eps = self.model(x_t, t, pos_enc)
        xt_prev_mean = self.predict_xt_prev_mean_from_eps(x_t, t, eps=eps)

        return xt_prev_mean, var

    def forward(self, x_T, pos_enc):
        """
        Algorithm 2.
        """
        x_t = x_T
        for time_step in reversed(range(self.T)):
            print(time_step)
            t = x_t.new_ones([x_T.shape[0], ], dtype=torch.long) * time_step
            mean, var= self.p_mean_variance(x_t=x_t, t=t, pos_enc=pos_enc)
            # no noise when t == 0
            if time_step > 0:
                noise = torch.randn_like(x_t)
            else:
                noise = 0
            x_t = mean + torch.sqrt(var) * noise
            assert torch.isnan(x_t).int().sum() == 0, "nan in tensor."
        x_0 = x_t
        return torch.clip(x_0, -1, 1)   
    
class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)

class TimeEmbedding(nn.Module):
    def __init__(self, T, d_model, dim):
        assert d_model % 2 == 0
        super().__init__()
        emb = torch.arange(0, d_model, step=2) / d_model * math.log(10000)
        emb = torch.exp(-emb)
        pos = torch.arange(T).float()
        emb = pos[:, None] * emb[None, :]
        assert list(emb.shape) == [T, d_model // 2]
        emb = torch.stack([torch.sin(emb), torch.cos(emb)], dim=-1)
        assert list(emb.shape) == [T, d_model // 2, 2]
        emb = emb.view(T, d_model)

        self.timembedding = nn.Sequential(
            nn.Embedding.from_pretrained(emb),
            nn.Linear(d_model, dim),
            Swish(),
            nn.Linear(dim, dim),
        )
        self.initialize()

    def initialize(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                init.xavier_uniform_(module.weight)
                init.zeros_(module.bias)

    def forward(self, t):
        emb = self.timembedding(t)
        return emb

class DownSample(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.main = nn.Conv2d(in_ch, in_ch, 3, stride=2, padding=1)
        self.initialize()

    def initialize(self):
        init.xavier_uniform_(self.main.weight)
        init.zeros_(self.main.bias)

    def forward(self, x, temb):
        x = self.main(x)
        return x

class UpSample(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.main = nn.Conv2d(in_ch, in_ch, 3, stride=1, padding=1)
        self.initialize()

    def initialize(self):
        init.xavier_uniform_(self.main.weight)
        init.zeros_(self.main.bias)

    def forward(self, x, temb):
        _, _, H, W = x.shape
        x = F.interpolate(
            x, scale_factor=2, mode='nearest')
        x = self.main(x)
        return x

class AttnBlock(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.group_norm = nn.GroupNorm(32, in_ch)
        self.proj_q = nn.Conv2d(in_ch, in_ch, 1, stride=1, padding=0)
        self.proj_k = nn.Conv2d(in_ch, in_ch, 1, stride=1, padding=0)
        self.proj_v = nn.Conv2d(in_ch, in_ch, 1, stride=1, padding=0)
        self.proj = nn.Conv2d(in_ch, in_ch, 1, stride=1, padding=0)
        self.initialize()

    def initialize(self):
        for module in [self.proj_q, self.proj_k, self.proj_v, self.proj]:
            init.xavier_uniform_(module.weight)
            init.zeros_(module.bias)
        init.xavier_uniform_(self.proj.weight, gain=1e-5)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.group_norm(x)
        q = self.proj_q(h)
        k = self.proj_k(h)
        v = self.proj_v(h)

        q = q.permute(0, 2, 3, 1).view(B, H * W, C)
        k = k.view(B, C, H * W)
        w = torch.bmm(q, k) * (int(C) ** (-0.5))
        assert list(w.shape) == [B, H * W, H * W]
        w = F.softmax(w, dim=-1)

        v = v.permute(0, 2, 3, 1).view(B, H * W, C)
        h = torch.bmm(w, v)
        assert list(h.shape) == [B, H * W, C]
        h = h.view(B, H, W, C).permute(0, 3, 1, 2)
        h = self.proj(h)

        return x + h

class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, tdim, dropout, attn=False):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.GroupNorm(32, in_ch),
            Swish(),
            nn.Conv2d(in_ch, out_ch, 3, stride=1, padding=1),
        )
        self.temb_proj = nn.Sequential(
            Swish(),
            nn.Linear(tdim, out_ch),
        )
        self.block2 = nn.Sequential(
            nn.GroupNorm(32, out_ch),
            Swish(),
            nn.Dropout(dropout),
            nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1),
        )
        if in_ch != out_ch:
            self.shortcut = nn.Conv2d(in_ch, out_ch, 1, stride=1, padding=0)
        else:
            self.shortcut = nn.Identity()
        if attn:
            self.attn = AttnBlock(out_ch)
        else:
            self.attn = nn.Identity()
        self.initialize()

    def initialize(self):
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                init.xavier_uniform_(module.weight)
                init.zeros_(module.bias)
        init.xavier_uniform_(self.block2[-1].weight, gain=1e-5)

    def forward(self, x, temb):
        h = self.block1(x)
        h += self.temb_proj(temb)[:, :, None, None]
        h = self.block2(h)

        h = h + self.shortcut(x)
        h = self.attn(h)
        return h

class UNet(nn.Module):
    def __init__(self, T, ch, ch_mult, attn, num_res_blocks, dropout, input_c=3):
        super().__init__()
        assert all([i < len(ch_mult) for i in attn]), 'attn index out of bound'
        tdim = ch * 4
        self.time_embedding = TimeEmbedding(T, ch, tdim)

        self.head = nn.Conv2d(input_c, ch, kernel_size=3, stride=1, padding=1)
        self.downblocks = nn.ModuleList()
        chs = [ch]  # record output channel when dowmsample for upsample
        now_ch = ch
        for i, mult in enumerate(ch_mult):
            out_ch = ch * mult
            for _ in range(num_res_blocks):
                self.downblocks.append(ResBlock(
                    in_ch=now_ch, out_ch=out_ch, tdim=tdim,
                    dropout=dropout, attn=(i in attn)))
                now_ch = out_ch
                chs.append(now_ch)
            if i != len(ch_mult) - 1:
                self.downblocks.append(DownSample(now_ch))
                chs.append(now_ch)

        self.middleblocks = nn.ModuleList([
            ResBlock(now_ch, now_ch, tdim, dropout, attn=True),
            ResBlock(now_ch, now_ch, tdim, dropout, attn=False),
        ])

        self.upblocks = nn.ModuleList()
        for i, mult in reversed(list(enumerate(ch_mult))):
            out_ch = ch * mult
            for _ in range(num_res_blocks + 1):
                self.upblocks.append(ResBlock(
                    in_ch=chs.pop() + now_ch, out_ch=out_ch, tdim=tdim,
                    dropout=dropout, attn=(i in attn)))
                now_ch = out_ch
            if i != 0:
                self.upblocks.append(UpSample(now_ch))
        assert len(chs) == 0

        self.tail = nn.Sequential(
            nn.GroupNorm(32, now_ch),
            Swish(),
            nn.Conv2d(now_ch, input_c, 3, stride=1, padding=1)
        )
        self.initialize()

        self.adain = AdaIN(128, 4)
    def initialize(self):
        init.xavier_uniform_(self.head.weight)
        init.zeros_(self.head.bias)
        init.xavier_uniform_(self.tail[-1].weight, gain=1e-5)
        init.zeros_(self.tail[-1].bias)

    def forward(self, x, t, pos_enc):
        # Timestep embedding
        temb = self.time_embedding(t)
        # Downsampling
        h = self.head(x)
        hs = [h]
        # print(f"unet x = {x.shape}")
        # print(f"unet pos_enc={pos_enc.shape}")
        # print(f"self.downblocks={len(self.downblocks)}")
        for layer in self.downblocks[0:2]:
            h = layer(h, temb)
            hs.append(h)
        # print(f"1 hs[-1].shape={hs[-1].shape}")
        # print(f"1 hs len = {len(hs)}")

        pos = self.adain(h, pos_enc)
        # print(f"pos = {pos.shape}")
        h = pos
        hs[-1] = h
        # print(f"2 hs[-1].shape={hs[-1].shape}")
        # print(f"2 hs len = {len(hs)}")
        for layer in self.downblocks[2:]:
            h = layer(h, temb)
            hs.append(h)
        # Middle
        for layer in self.middleblocks:
            h = layer(h, temb)
        # Upsampling
        for layer in self.upblocks:
            if isinstance(layer, ResBlock):
                h = torch.cat([h, hs.pop()], dim=1)
            h = layer(h, temb)
        h = self.tail(h)

        assert len(hs) == 0
        return h

class AdaIN(nn.Module):
    def __init__(self, in_channels, pos_channels=2, alpha=0.05): # 0.1 0.05
        super(AdaIN, self).__init__()
        self.alpha = alpha
        self.gamma_conv = nn.Conv2d(pos_channels, in_channels, kernel_size=1)
        self.beta_conv  = nn.Conv2d(pos_channels, in_channels, kernel_size=1)

    def forward(self, x, pos):

        gamma = self.gamma_conv(pos)
        beta  = self.beta_conv(pos)
        # print(f"pos={pos.shape}")
        # print(f"gamma={gamma.shape}")
        # print(f"x={x.shape}")
        # print(f"beta={beta.shape}")

        return (1-self.alpha)*x + self.alpha*(gamma * x + beta)
    
def split_blocks(imgs, P, Q):
    B, C, H, W = imgs.shape
    H_b = H // P
    W_b = W // Q

    blocks = []
    for i in range(H_b):
        for j in range(W_b):
            block = imgs[:, :, i*P:(i+1)*P, j*Q:(j+1)*Q]
            blocks.append(block)

    blocks = torch.stack(blocks, dim=2)  # (B, C, N, P, Q)
    return blocks

def train(modelConfig: Dict, dataloader, chaotic_train):
    device = torch.device(modelConfig["device"])

    # model setup
    net_model = UNet(T=modelConfig["T"], ch=modelConfig["channel"], ch_mult=modelConfig["channel_mult"], attn=modelConfig["attn"],
                     num_res_blocks=modelConfig["num_res_blocks"], dropout=modelConfig["dropout"], input_c =modelConfig["channel_in"]).to(device)
    if modelConfig["training_load_weight"] is not None:
        net_model.load_state_dict(torch.load(os.path.join(
            modelConfig["save_weight_dir"], modelConfig["training_load_weight"]), map_location=device))
    optimizer = torch.optim.AdamW(
        net_model.parameters(), lr=modelConfig["lr"], weight_decay=1e-4)
    cosineScheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer=optimizer, T_max=modelConfig["epoch"], eta_min=0, last_epoch=-1)
    warmUpScheduler = GradualWarmupScheduler(
        optimizer=optimizer, multiplier=modelConfig["multiplier"], warm_epoch=modelConfig["epoch"] // 10, after_scheduler=cosineScheduler)
    trainer = GaussianDiffusionTrainer(
        net_model, modelConfig["beta_1"], modelConfig["beta_T"], modelConfig["T"]).to(device)

    # start training
    for e in range(modelConfig["epoch"]):
        i = 0
        with tqdm(dataloader, dynamic_ncols=True) as tqdmDataLoader:
            for images, pos_enc, _, perm, imgs_o in tqdmDataLoader:
                i += 1
                # train
                optimizer.zero_grad()
                x_0 = images.to(device)
                pos_enc = pos_enc.to(device)
                perm = perm.to(device)                
                loss = trainer(x_0, pos_enc).sum() / 1000.
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    net_model.parameters(), modelConfig["grad_clip"])
                optimizer.step()
                tqdmDataLoader.set_postfix(ordered_dict={
                    "epoch": e,
                    "loss: ": loss.item(),
                    "img shape: ": x_0.shape,
                    "LR": optimizer.state_dict()['param_groups'][0]["lr"]
                })

                # H_b = x_0.shape[2] // chaotic_train.P
                # W_b = x_0.shape[3] // chaotic_train.Q
                # B = x_0.size(0)
                # channels_in = x_0.shape[1]
                # inverse_perm = torch.argsort(perm, dim=1)
                # data_blocks = split_blocks(x_0, chaotic_train.P, chaotic_train.Q)
                # print(f"data_blocks={data_blocks.device}") 
                # print(f"inverse_perm={inverse_perm.device}") 
                # print(f"")    
                # data_blocks_restored = data_blocks.gather(
                #     2,
                #     inverse_perm.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
                #     .expand(-1, channels_in, -1, chaotic_train.P, chaotic_train.Q)
                # )
                # data_imgs_restored = (
                #     data_blocks_restored
                #     .view(B, channels_in, H_b, W_b, chaotic_train.P, chaotic_train.Q)
                #     .permute(0, 1, 2, 4, 3, 5)
                #     .contiguous()
                #     .view(B, channels_in, modelConfig["img_size"], modelConfig["img_size"])
                # )
                # save_image(data_imgs_restored.data[:25], f"results/ddpm/images1/{e}_{i}_n.png", nrow=5, normalize=True)

        warmUpScheduler.step()
    torch.save(net_model.state_dict(), os.path.join(
        modelConfig["save_weight_dir"], 'ckpt_' + str(e) + "_.pt"))


def eval(modelConfig: Dict, dataloader, chaotic_train):
    # load model and evaluate
    images, pos_enc, _, perm, imgs_o = next(iter(dataloader))

    with torch.no_grad():
        device = torch.device(modelConfig["device"])
        x_0 = images.to(device)
        pos_enc = pos_enc.to(device)
        perm = perm.to(device)
        model = UNet(T=modelConfig["T"], ch=modelConfig["channel"], ch_mult=modelConfig["channel_mult"], attn=modelConfig["attn"],
                     num_res_blocks=modelConfig["num_res_blocks"], dropout=0., input_c =modelConfig["channel_in"])
        ckpt = torch.load(os.path.join(
            modelConfig["save_weight_dir"], modelConfig["test_load_weight"]), map_location=device)
        model.load_state_dict(ckpt)
        print("model load weight done.")
        model.eval()
        sampler = GaussianDiffusionSampler(
            model, modelConfig["beta_1"], modelConfig["beta_T"], modelConfig["T"]).to(device)
        # Sampled from standard normal distribution
        noisyImage = torch.randn(
            size=[modelConfig["batch_size"], modelConfig["channel_in"], 32, 32], device=device)
        saveNoisy = torch.clamp(noisyImage * 0.5 + 0.5, 0, 1)
        save_image(saveNoisy, os.path.join(
            modelConfig["sampled_dir"], modelConfig["sampledNoisyImgName"]), nrow=modelConfig["nrow"])
        sampledImgs = sampler(noisyImage, pos_enc)
        sampledImgs = sampledImgs * 0.5 + 0.5  # [0 ~ 1]

        H_b = x_0.shape[2] // chaotic_train.P
        W_b = x_0.shape[3] // chaotic_train.Q
        B = x_0.size(0)
        channels_in = x_0.shape[1]
        inverse_perm = torch.argsort(perm, dim=1)
        data_blocks = split_blocks(sampledImgs, chaotic_train.P, chaotic_train.Q)
        print(f"data_blocks={data_blocks.device}") 
        print(f"inverse_perm={inverse_perm.device}") 
        print(f"")    
        data_blocks_restored = data_blocks.gather(
            2,
            inverse_perm.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
            .expand(-1, channels_in, -1, chaotic_train.P, chaotic_train.Q)
        )
        data_imgs_restored = (
            data_blocks_restored
            .view(B, channels_in, H_b, W_b, chaotic_train.P, chaotic_train.Q)
            .permute(0, 1, 2, 4, 3, 5)
            .contiguous()
            .view(B, channels_in, modelConfig["img_size"], modelConfig["img_size"])
        )
        
        save_image(sampledImgs, os.path.join(
            modelConfig["sampled_dir"],  modelConfig["sampledImgName"]), nrow=modelConfig["nrow"])
        save_image(data_imgs_restored, os.path.join(
            modelConfig["sampled_dir"],  modelConfig["data_imgs_restored"]), nrow=modelConfig["nrow"])

def main(model_config = None):
    modelConfig = {
        "state": "eval", # or eval train
        "epoch": 200,
        "batch_size": 80,
        "T": 1000,
        "channel": 128,
        "channel_mult": [1, 2, 3, 4],
        "attn": [2],
        "num_res_blocks": 2,
        "dropout": 0.15,
        "lr": 1e-4,
        "multiplier": 2.,
        "beta_1": 1e-4,
        "beta_T": 0.02,
        "img_size": 32,
        "grad_clip": 1.,
        "device": "cuda:0", ### MAKE SURE YOU HAVE A GPU !!!
        "training_load_weight": None,
        "save_weight_dir": "./results/ddpm/checkpoints/",
        "test_load_weight": "ckpt_199_.pt",
        "sampled_dir": "./results/ddpm/sampledImgs/",
        "sampledNoisyImgName": "NoisyNoGuidenceImgs.png",
        "sampledImgName": "SampledNoGuidenceImgs.png",
        "data_imgs_restored":"SampledNoGuidenceImgs_r.png",
        "nrow": 8
        }
    if model_config is not None:
        # modelConfig = model_config
        modelConfig.update(model_config)

    args = get_args()
    modelConfig.update(args)

    os.makedirs(modelConfig["save_weight_dir"], exist_ok=True)
    os.makedirs(modelConfig["sampled_dir"], exist_ok=True)

    config_path = os.path.join(modelConfig["save_weight_dir"], "config.json")
    with open(config_path, "w") as f:
        json.dump(modelConfig, f, indent=4)

    print("Model Config:")
    for k, v in modelConfig.items():
        print(f"{k}: {v}")

    # dataset

    # dataset
    if modelConfig["dataset"] == 'mnist':
        os.makedirs("../data/mnist", exist_ok=True)
        dataset_train = datasets.MNIST('../data/mnist', train=True, download=True,
                        transform=transforms.Compose(
                        [transforms.Resize(modelConfig["img_size"]), 
                         transforms.ToTensor(), 
                         transforms.Normalize([0.5], [0.5])]
                ))
        # dataset_test = datasets.MNIST('../data/mnist', train=False, download=True,
        #                 transform=transforms.Compose(
        #                 [transforms.Resize(modelConfig["img_size"]), 
        #                  transforms.ToTensor(), 
        #                  transforms.Normalize([0.5], [0.5])]
        #         ))        
    elif modelConfig["dataset"] == 'cifar10':
        os.makedirs("../data/cifar10", exist_ok=True)
        dataset_train = datasets.CIFAR10(
            root='../data/cifar10', train=True, download=True,
            transform=transforms.Compose([
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]))

    else:
        os.makedirs("../data/cifar100", exist_ok=True)
        dataset_train = datasets.CIFAR100(
                "../data/cifar100",
                train=True,
                download=True,
                transform=transforms.Compose(
                    [transforms.Resize(modelConfig["img_size"]), transforms.ToTensor(), transforms.Normalize([0.5], [0.5])]
                ),
            )  

    chaotic_train = ChaoticBlockDataset(
        dataset_train,
        P=2,Q=2,
        x0=0.3,y0=0.5,theta=0.7
    )    
    dataloader = DataLoader(
        chaotic_train, batch_size=modelConfig["batch_size"], shuffle=True, num_workers=4, drop_last=True, pin_memory=True)

    if modelConfig["state"] == "train":
        train(modelConfig, dataloader, chaotic_train)
    else:
        eval(modelConfig, dataloader, chaotic_train)

def get_args():
    parser = argparse.ArgumentParser(description="DDPM Training")

    parser.add_argument('--state', default='eval', choices=['train', 'eval'])
    parser.add_argument('--epoch', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=80)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--img_size', type=int, default=32)
    parser.add_argument("--dataset", type=str, default='mnist', help="type of datasets")
    parser.add_argument('--channel_in', type=int, default=1)

    parser.add_argument('--device', default='cuda:0')

    parser.add_argument('--T', type=int, default=1000)
    parser.add_argument('--channel', type=int, default=128)
    parser.add_argument('--dropout', type=float, default=0.15)

    parser.add_argument('--save_weight_dir', default="./results/ddpm/checkpoints/")
    parser.add_argument('--test_load_weight', default="ckpt_199_.pt")
    parser.add_argument('--sampled_dir', default="./results/ddpm/sampledImgs/")



    return vars(parser.parse_args())

if __name__ == '__main__':
    main()