import argparse
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import re

from torchvision.utils import save_image
from torch.autograd import Variable

from chaotic import ChaoticBlockDataset  # 你原来的乱序数据集

# -----------------
# 参数
# -----------------
parser = argparse.ArgumentParser()
parser.add_argument("--n_epochs", type=int, default=200)
parser.add_argument("--batch_size", type=int, default=64)
parser.add_argument("--lr", type=float, default=0.0002)
parser.add_argument("--b1", type=float, default=0.5)
parser.add_argument("--b2", type=float, default=0.999)
parser.add_argument("--n_cpu", type=int, default=8, help="number of cpu threads to use during batch generation")
parser.add_argument("--latent_dim", type=int, default=100)
parser.add_argument("--img_size", type=int, default=32)
parser.add_argument("--dataset", type=str, default='mnist', help="type of datasets")
parser.add_argument("--channels", type=int, default=1)
parser.add_argument("--sample_interval", type=int, default=400)
parser.add_argument("--save_interval", type=int, default=50)
opt = parser.parse_args()
print(opt)

cuda = True if torch.cuda.is_available() else False
Tensor = torch.cuda.FloatTensor if cuda else torch.FloatTensor
os.makedirs("images", exist_ok=True)

# -----------------
# 权重初始化
# -----------------
def weights_init_normal(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        torch.nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm2d") != -1:
        torch.nn.init.normal_(m.weight.data, 1.0, 0.02)
        torch.nn.init.constant_(m.bias.data, 0.0)

class AdaIN(nn.Module):
    def __init__(self, in_channels, pos_channels=2, alpha=0.05): # 0.1
        super(AdaIN, self).__init__()
        self.alpha = alpha
        self.gamma_conv = nn.Conv2d(pos_channels, in_channels, kernel_size=1)
        self.beta_conv  = nn.Conv2d(pos_channels, in_channels, kernel_size=1)

    def forward(self, x, pos):

        gamma = self.gamma_conv(pos)
        beta  = self.beta_conv(pos)

        return (1-self.alpha)*x + self.alpha*(gamma * x + beta)


# -----------------
# Generator
# -----------------
class Generator(nn.Module):
    def __init__(self, latent_dim, channels, code_dim, alpha=0.1):
        super(Generator, self).__init__()
        self.init_size = opt.img_size // 4
        self.alpha = alpha
        self.l1 = nn.Sequential(nn.Linear(latent_dim, 128 * self.init_size ** 2))
        self.conv_blocks = nn.Sequential(
            nn.BatchNorm2d(128),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(128,128,3,1,1),
            nn.BatchNorm2d(128, 0.8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(128,64,3,1,1),
            nn.BatchNorm2d(64,0.8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64,channels,3,1,1),
            nn.Tanh()
        )
        self.adain1 = AdaIN(128, 4)
        self.adain2 = AdaIN(128, code_dim)

    def forward(self, z, pos):
        out = self.l1(z)
        out = out.view(out.shape[0], 128, self.init_size, self.init_size)
        pos = F.interpolate(pos, size=(8,8), mode='bilinear') * self.alpha
        out = self.adain1(out, pos)
        out = self.conv_blocks[0:5](out)
        # out = self.adain2(out, F.interpolate(code, size=(out.shape[2], out.shape[3])))
        out = self.conv_blocks[5:](out)
        return out
# -----------------
# Discriminator
# -----------------
class Discriminator(nn.Module):
    def __init__(self, channels, code_dim, alpha=0.1):
        super(Discriminator, self).__init__()
        def block(in_filters,out_filters,bn=True):
            layers=[nn.Conv2d(in_filters,out_filters,3,2,1), nn.LeakyReLU(0.2,inplace=True), nn.Dropout2d(0.25)]
            if bn:
                layers.append(nn.BatchNorm2d(out_filters,0.8))
            return layers
        self.model = nn.Sequential(
            *block(channels,16,bn=False),
            *block(16,32),
            *block(32,64),
            *block(64,128)
        )
        self.alpha = alpha
        ds_size = opt.img_size // 2**4
        self.adv_layer = nn.Sequential(nn.Linear(128*ds_size*ds_size,1), nn.Sigmoid())
        self.adain = AdaIN(16, 4)

    def forward(self, img, pos):
        out = self.model[0:2](img)
        pos = F.interpolate(pos, size=(16,16), mode='bilinear')
        pos = self.alpha * pos
        out = self.adain(out, pos)
        out = self.model[2:](out)
        out = out.view(out.shape[0], -1)
        validity = self.adv_layer(out)
        return validity

# -----------------
# 初始化模型和优化器
# -----------------
generator = Generator(opt.latent_dim, opt.channels, code_dim=2)
discriminator = Discriminator(opt.channels, code_dim=2)
generator.apply(weights_init_normal)
discriminator.apply(weights_init_normal)

# Configure data loader
if opt.dataset == 'mnist':
    os.makedirs("../data/mnist", exist_ok=True)
    dataset_train = datasets.MNIST(
            "../data/mnist",
            train=True,
            download=True,
            transform=transforms.Compose(
                [transforms.Resize(opt.img_size), transforms.ToTensor(), transforms.Normalize([0.5], [0.5])]
            ),
        )
elif opt.dataset == 'cifar10':
    os.makedirs("../data/cifar10", exist_ok=True)
    dataset_train = datasets.CIFAR10(
            "../data/cifar10",
            train=True,
            download=True,
            transform=transforms.Compose(
                [transforms.Resize(opt.img_size), transforms.ToTensor(), transforms.Normalize([0.5], [0.5])]
            ),
        )
else:
    os.makedirs("../data/cifar100", exist_ok=True)
    dataset_train = datasets.CIFAR100(
            "../data/cifar100",
            train=True,
            download=True,
            transform=transforms.Compose(
                [transforms.Resize(opt.img_size), transforms.ToTensor(), transforms.Normalize([0.5], [0.5])]
            ),
        )    


chaotic_train = ChaoticBlockDataset(
    dataset_train,
    P=2,Q=2,  # 8，4，2
    x0=0.3,y0=0.5,theta=0.7
)
dataloader = DataLoader(chaotic_train, batch_size=opt.batch_size, shuffle=True)

adversarial_loss = nn.BCELoss()
if cuda:
    generator.cuda()
    discriminator.cuda()
    adversarial_loss.cuda()

optimizer_G = torch.optim.Adam(generator.parameters(), lr=opt.lr, betas=(opt.b1,opt.b2))
optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=opt.lr, betas=(opt.b1,opt.b2))

# -----------------
# 辅助 Loss 函数示例
# -----------------
def neighborhood_smooth_loss_orig(blocks, H_b, W_b):
    # blocks: (B, C, H_b*W_b, P, Q)
    B, C, N, P, Q = blocks.shape
    loss = 0.0
    for b in range(B):
        for i in range(H_b):
            for j in range(W_b - 1):
                idx1 = i * W_b + j
                idx2 = i * W_b + (j + 1)
                loss += F.l1_loss(blocks[b, :, idx1], blocks[b, :, idx2])
    return loss / (B * H_b * W_b)

def boundary_smooth_loss_orig(blocks, H_b, W_b):
    B, C, N, P, Q = blocks.shape
    loss = 0.0
    for b in range(B):
        for i in range(H_b - 1):
            for j in range(W_b):
                idx1 = i * W_b + j
                idx2 = (i + 1) * W_b + j
                loss += F.l1_loss(blocks[b, :, idx1], blocks[b, :, idx2])
    return loss / (B * H_b * W_b)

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

ckpt_dir = "/root/lanyun-tmp/BlockShuffle/results/gan/checkpoints"

start_epoch = 0
latest_ckpt = None
latest_epoch = -1

if os.path.exists(ckpt_dir):
    for f in os.listdir(ckpt_dir):
        if f.endswith(".pth"):
            m = re.search(r'epoch_(\d+)', f)
            if m:
                epoch_num = int(m.group(1))
                if epoch_num > latest_epoch:
                    latest_epoch = epoch_num
                    latest_ckpt = os.path.join(ckpt_dir, f)

#  checkpoint
if latest_ckpt is not None:
    print(f"load checkpoint: {latest_ckpt}")
    checkpoint = torch.load(latest_ckpt, map_location="cuda")

    generator.load_state_dict(checkpoint['generator_state_dict'])
    discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
    optimizer_G.load_state_dict(checkpoint['optimizer_G_state_dict'])
    optimizer_D.load_state_dict(checkpoint['optimizer_D_state_dict'])

    start_epoch = checkpoint['epoch'] + 1
    print(f"from epoch {start_epoch} to train")
else:
    print("not exit checkpoint，start train")

for epoch in range(start_epoch, opt.n_epochs):
    for i, (imgs, pos_enc, _, perm, imgs_o) in enumerate(dataloader):
        B = imgs.size(0)
        imgs, pos_enc = imgs.type(Tensor), pos_enc.type(Tensor)
        device = imgs.device
        perm = perm.long().to(device)
        imgs_o = imgs_o.type(Tensor)
        # -----------------
        # Generator
        # -----------------
        optimizer_G.zero_grad()
        z = Tensor(np.random.normal(0,1,(B,opt.latent_dim)))
        gen_imgs = generator(z, pos_enc)

        # 恢复原图顺序
        H_b = imgs.shape[2] // chaotic_train.P
        W_b = imgs.shape[3] // chaotic_train.Q
        inverse_perm = torch.argsort(perm, dim=1)  

        # blocks = gen_imgs.unfold(2, chaotic_train.P, chaotic_train.P).unfold(3, chaotic_train.Q, chaotic_train.Q)
        # blocks = blocks.permute(0, 1, 2, 3, 4, 5).contiguous()  # 
        # blocks = blocks.view(B, opt.channels, H_b*W_b, chaotic_train.P, chaotic_train.Q)
        # blocks_restored = torch.zeros_like(blocks)
        # for b in range(B):
        #     for idx_new in range(H_b*W_b):
        #         idx_old = inverse_perm[b, idx_new]  
        #         blocks_restored[b, :, idx_old] = blocks[b, :, idx_new]
        # gen_imgs_restored = blocks_restored.view(B,opt.channels,opt.img_size,opt.img_size)

        blocks = split_blocks(gen_imgs, chaotic_train.P, chaotic_train.Q)      
        blocks_restored = blocks.gather(
            2,
            inverse_perm.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
            .expand(-1, opt.channels, -1, chaotic_train.P, chaotic_train.Q)
        )

        gen_imgs_restored = (
            blocks_restored
            .view(B, opt.channels, H_b, W_b, chaotic_train.P, chaotic_train.Q)
            .permute(0, 1, 2, 4, 3, 5)
            .contiguous()
            .view(B, opt.channels, opt.img_size, opt.img_size)
        )

        blocks_i = split_blocks(imgs, chaotic_train.P, chaotic_train.Q)      
        blocks_i_restored = blocks_i.gather(
            2,
            inverse_perm.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
            .expand(-1, opt.channels, -1, chaotic_train.P, chaotic_train.Q)
        )

        imgs_restored = (
            blocks_i_restored
            .view(B, opt.channels, H_b, W_b, chaotic_train.P, chaotic_train.Q)
            .permute(0, 1, 2, 4, 3, 5)
            .contiguous()

            .view(B, opt.channels, opt.img_size, opt.img_size)
        )
                # Loss
        # blocks_i_restored = torch.zeros_like(blocks_i)
        # for b in range(B):
        #     for idx_new in range(H_b*W_b):
        #         blocks_i_restored[b, :, idx_new] = blocks_i[b, :, inverse_perm[b, idx_new]]

        # # 拼回图片
        # imgs_restored = torch.zeros_like(imgs)
        # for b in range(B):
        #     for idx in range(blocks_i_restored.shape[2]):
        #         i = idx // W_b
        #         j = idx % W_b
        #         imgs_restored[b, :,i*chaotic_train.P:(i+1)*chaotic_train.P, \
        #                       j*chaotic_train.Q:(j+1)*chaotic_train.Q] = blocks_i_restored[b,:,idx]                


        valid = Variable(Tensor(B,1).fill_(1.0), requires_grad=False)
        g_adv = adversarial_loss(discriminator(gen_imgs, pos_enc), valid)
        neigh_loss = neighborhood_smooth_loss_orig(blocks_restored, H_b, W_b)
        boundary_loss = boundary_smooth_loss_orig(blocks_restored, H_b, W_b)
        g_loss = g_adv + 0.1*neigh_loss + 0.1*boundary_loss
        g_loss = g_adv 

        g_loss.backward()
        optimizer_G.step()

        # -----------------
        # Discriminator
        # -----------------
        optimizer_D.zero_grad()
        real_loss = adversarial_loss(discriminator(imgs, pos_enc), valid)
        fake_loss = adversarial_loss(discriminator(gen_imgs.detach(), pos_enc), Variable(Tensor(B,1).fill_(0.0)))
        d_loss = (real_loss + fake_loss)/2
        d_loss.backward()
        optimizer_D.step()

        # -----------------
        # 日志
        # -----------------
        print(f"[Epoch {epoch}/{opt.n_epochs}] [Batch {i}/{len(dataloader)}] [D loss: {d_loss.item():.4f}] [G loss: {g_loss.item():.4f}]")
        if (i+1) % opt.sample_interval == 0:
            save_image(gen_imgs_restored.data[:25], f"results/gan/images_P1/{epoch}_{i}.png", nrow=5, normalize=True)
            save_image(imgs_restored.data[:25], f"results/gan/images1/{epoch}_{i}_n.png", nrow=5, normalize=True)
            save_image(imgs_o.data[:25], f"results/gan/images_o/{epoch}_{i}.png", nrow=5, normalize=True)
            save_image(imgs.data[:25], f"results/gan/images_c/{epoch}_{i}.png", nrow=5, normalize=True)

    if (epoch+1) % opt.save_interval == 0:
        torch.save({
            'epoch': epoch,
            'generator_state_dict': generator.state_dict(),
            'discriminator_state_dict': discriminator.state_dict(),
            'optimizer_G_state_dict': optimizer_G.state_dict(),
            'optimizer_D_state_dict': optimizer_D.state_dict(),
        }, f"/root/lanyun-tmp/BlockShuffle/results/gan/checkpoints/checkpoint_epoch_{epoch+1}.pth")    