"""https://github.com/AntixK/PyTorch-VAE/blob/master/models/vanilla_vae.py"""
import os
import re
import argparse
import torch
import torch.utils.data
from torch import nn, optim
from torch.nn import functional as F
from torchvision import datasets, transforms
from torchvision.utils import save_image

from chaotic import ChaoticBlockDataset 


class VAE(nn.Module):
    def __init__(self,
                 in_channels,
                 latent_dim,
                 hidden_dims=None,
                 alpha=0.1,
                 **kwargs):
        super(VAE, self).__init__()

        self.latent_dim = latent_dim
        self.in_channels = in_channels
        self.alpha = alpha

        modules = []
        if hidden_dims is None:
            hidden_dims = [16, 32, 64] #, 512

        # Build Encoder
        for h_dim in hidden_dims:
            modules.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, out_channels=h_dim,
                              kernel_size= 3, stride= 2, padding  = 1),
                    nn.BatchNorm2d(h_dim),
                    nn.LeakyReLU())
            )
            in_channels = h_dim
        self.encoder = nn.Sequential(*modules)
        # self.fc_mu = nn.Linear(64*7*7, latent_dim)
        # self.fc_var = nn.Linear(64*7*7, latent_dim)
        self.fc_mu = nn.Linear(64*4*4, latent_dim)
        self.fc_var = nn.Linear(64*4*4, latent_dim)

        self.adain = AdaIN(32, 4)
        # Build Decoder
        modules = []

        # self.decoder_input = nn.Linear(latent_dim, 64*7*7)
        self.decoder_input = nn.Linear(latent_dim, 64*4*4)


        hidden_dims.reverse()

        for i in range(len(hidden_dims) - 1):
            modules.append(
                nn.Sequential(
                    nn.ConvTranspose2d(hidden_dims[i],
                                       hidden_dims[i + 1],
                                       kernel_size=3,
                                       stride = 2,
                                       padding=1,
                                       output_padding=1), #1
                    nn.BatchNorm2d(hidden_dims[i + 1]),
                    nn.LeakyReLU())
            )
            out_channels = hidden_dims[i + 1]

        modules.append(
            nn.Sequential(
                    nn.ConvTranspose2d(out_channels,
                                       out_channels,
                                       kernel_size=3,
                                       stride = 2,
                                       padding=1,
                                       output_padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.LeakyReLU())         
        )
        # print(f"decode modules out_channels, in_ channels={out_channels,in_channels}")
        # print(f"decode modules={modules}")
        self.decoder = nn.Sequential(*modules)

        # self.final_layer = nn.Sequential(
        #                     nn.Conv2d(32, self.in_channels, 3, padding=1),
        #                     nn.Tanh())

        self.final_layer = nn.Sequential(
                            nn.Conv2d(16, self.in_channels, 3, padding=1),
                            nn.Tanh())
    def encode(self, input, pos=0):
        """
        Encodes the input by passing through the encoder network
        and returns the latent codes.
        :param input: (Tensor) Input tensor to encoder [N x C x H x W]
        :return: (Tensor) List of latent codes
        """
        # print(f"encode input={input.shape}")
        # print(f"pos 1 ={pos.shape} ")
        result = self.encoder[0:2](input)
        # print(f"encode 1 result={result.shape}")
        pos = self.alpha * F.interpolate(pos, size=(8,8), mode='bilinear')
        # print(f"pos 2 ={pos.shape} ")
        result = self.adain(result, pos)
        # result = result
        # print(f"encode 2 result={result.shape}")

        result = self.encoder[2:](result)
        # print(f"encode 3 result={result.shape}")

        result = torch.flatten(result, start_dim=1)
        # print(f"encode 4 result={result.shape}")

        # Split the result into mu and var components
        # of the latent Gaussian distribution
        mu = self.fc_mu(result)
        # print(f"encode mu={mu.shape}")

        log_var = self.fc_var(result)

        return [mu, log_var]

    def decode(self, z):
        """
        Maps the given latent codes
        onto the image space.
        :param z: (Tensor) [B x D]
        :return: (Tensor) [B x C x H x W]
        """
        result = self.decoder_input(z)
        # print(f"decode z={z.shape}")
        # print(f"decode 1 result = {result.shape}")
        # result = result.view(-1, 512, 2, 2)
        # result = result.view(-1, 64, 7, 7)
        result = result.view(-1, 64, 4, 4)

        # print(f"decode 2 result={result.shape}")
        result = self.decoder(result)
        # print(f"decode 3 result={result.shape}")
        result = self.final_layer(result)
        # print(f"decode 4 result={result.shape}")
        return result

    def reparameterize(self, mu, logvar):
        """
        Reparameterization trick to sample from N(mu, var) from
        N(0,1).
        :param mu: (Tensor) Mean of the latent Gaussian [B x D]
        :param logvar: (Tensor) Standard deviation of the latent Gaussian [B x D]
        :return: (Tensor) [B x D]
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return eps * std + mu

    def forward(self, input, pos, **kwargs):
        mu, log_var = self.encode(input, pos)
        z = self.reparameterize(mu, log_var)
        return  [self.decode(z), input, mu, log_var]

    def loss_function(self,
                      *args,
                      **kwargs) -> dict:
        """
        Computes the VAE loss function.
        KL(N(\mu, \sigma), N(0, 1)) = \log \frac{1}{\sigma} + \frac{\sigma^2 + \mu^2}{2} - \frac{1}{2}
        :param args:
        :param kwargs:
        :return:
        """
        recons = args[0]
        input = args[1]
        mu = args[2]
        log_var = args[3]

        kld_weight = kwargs['M_N'] # Account for the minibatch samples from the dataset
        recons_loss =F.mse_loss(recons, input)


        kld_loss = torch.mean(-0.5 * torch.sum(1 + log_var - mu ** 2 - log_var.exp(), dim = 1), dim = 0)

        loss = recons_loss + kld_weight * kld_loss
        return loss

    def sample(self,
               num_samples,
               current_device, **kwargs):
        """
        Samples from the latent space and return the corresponding
        image space map.
        :param num_samples: (Int) Number of samples
        :param current_device: (Int) Device to run the model
        :return: (Tensor)
        """
        z = torch.randn(num_samples,
                        self.latent_dim)

        z = z.to(current_device)
        print(f"z={z.device}")
        samples = self.decode(z)
        print(f"samples={samples.device}")
        return samples

    def generate(self, x, **kwargs):
        """
        Given an input image x, returns the reconstructed image
        :param x: (Tensor) [B x C x H x W]
        :return: (Tensor) [B x C x H x W]
        """

        return self.forward(x)[0]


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


# # Reconstruction + KL divergence losses summed over all elements and batch
# def loss_function(recon_x, x, mu, logvar):
#     BCE = F.binary_cross_entropy(recon_x, x.view(-1, 784), reduction='sum')

#     # see Appendix B from VAE paper:
#     # Kingma and Welling. Auto-Encoding Variational Bayes. ICLR, 2014
#     # https://arxiv.org/abs/1312.6114
#     # 0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
#     KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

#     return BCE + KLD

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

def train(model, epoch, device):
    model.train()
    train_loss = 0
    for batch_idx, (data, pos_enc, _, perm, imgs_o) in enumerate(train_loader):
        data = data.to(device)
        pos_enc = pos_enc.to(device)
        perm = perm.long().to(device)
        imgs_o = imgs_o.to(device)
        optimizer.zero_grad()
        # recon_batch, mu, logvar = model(data)
        # print(f"data={data.shape}")
        results = model(data, pos_enc)
        # print(f"train results={results[0].shape}")
        # print(f"perm={perm.shape}") 
        # print(perm)

        # loss = loss_function(recon_batch, data, mu, logvar)
        loss = model.loss_function(*results, M_N=params['kld_weight'])
        loss.backward()
        train_loss += loss.item()
        optimizer.step()
        if batch_idx % args.log_interval == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(data), len(train_loader.dataset),
                100. * batch_idx / len(train_loader),
                loss.item()))

    print('====> Epoch: {} Average loss: {:.4f}'.format(
          epoch, train_loss / len(train_loader.dataset)))
    return perm
def test(model, epoch, device, chaotic_test):
    model.eval()
    test_loss = 0
    with torch.no_grad():
        for i, (data, pos_enc, _, perm, imgs_o) in enumerate(test_loader):
            B = data.size(0)
            data = data.to(device)
            pos_enc = pos_enc.to(device)
            perm = perm.to(device)
            # recon_batch, mu, logvar = model(data)
            results = model(data, pos_enc)
            # test_loss += loss_function(recon_batch, data, mu, logvar).item()
            test_loss += model.loss_function(*results, M_N=params['kld_weight']).item()

            if i == 0:
                n = min(data.size(0), 8)

                # 恢复原图顺序
                H_b = data.shape[2] // chaotic_test.P
                W_b = data.shape[3] // chaotic_test.Q
                inverse_perm = torch.argsort(perm, dim=1)
                print(f"results[0]={results[0].shape}")  
                gen_imgs = results[0].view(args.batch_size, args.channels, args.img_size, args.img_size)
                blocks = split_blocks(gen_imgs, chaotic_test.P, chaotic_test.Q)      
                blocks_restored = blocks.gather(
                    2,
                    inverse_perm.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
                    .expand(-1, args.channels, -1, chaotic_test.P, chaotic_test.Q)
                )
                print(f"test blocks_restored={blocks_restored.shape}")      

                gen_imgs_restored = (
                    blocks_restored
                    .view(B, args.channels, H_b, W_b, chaotic_test.P, chaotic_test.Q)
                    .permute(0, 1, 2, 4, 3, 5)
                    .contiguous()
                    .view(B, args.channels, args.img_size, args.img_size)
                )

                data_blocks = split_blocks(data, chaotic_test.P, chaotic_test.Q)      
                data_blocks_restored = data_blocks.gather(
                    2,
                    inverse_perm.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
                    .expand(-1, args.channels, -1, chaotic_test.P, chaotic_test.Q)
                )

                data_imgs_restored = (
                    data_blocks_restored
                    .view(B, args.channels, H_b, W_b, chaotic_test.P, chaotic_test.Q)
                    .permute(0, 1, 2, 4, 3, 5)
                    .contiguous()
                    .view(B, args.channels, args.img_size, args.img_size)
                )                
                # comparison = torch.cat([data[:n],
                #                       results[0].view(args.batch_size, 1, 28, 28)[:n]])
                comparison = torch.cat([data_imgs_restored[:n],
                                        gen_imgs_restored.data[:n]])
                save_image(comparison.cpu(),
                         'results/vae/images_m/reconstruction_' + str(epoch) + '.png', nrow=n, normalize=True)

    test_loss /= len(test_loader.dataset)
    print('====> Test set loss: {:.4f}'.format(test_loss))

if __name__ == "__main__":
    params = {'kld_weight': 0.00025}
    parser = argparse.ArgumentParser(description='VAE MNIST Example')
    parser.add_argument('--batch_size', type=int, default=128, metavar='N',
                        help='input batch size for training (default: 128)')
    parser.add_argument('--epochs', type=int, default=10, metavar='N',
                        help='number of epochs to train (default: 10)')
    parser.add_argument('--no-accel', action='store_true', 
                        help='disables accelerator')
    parser.add_argument('--seed', type=int, default=1, metavar='S',
                        help='random seed (default: 1)')
    parser.add_argument("--img_size", type=int, default=32)
    parser.add_argument("--dataset", type=str, default='mnist', help="type of datasets")
    parser.add_argument('--log-interval', type=int, default=10, metavar='N',
                        help='how many batches to wait before logging training status')
    parser.add_argument("--channels", type=int, default=1)
    parser.add_argument("--latent_dim", type=int, default=100)
    parser.add_argument("--sample_num", type=int, default=64)
    parser.add_argument("--save_interval", type=int, default=50)
    args = parser.parse_args()

    # use_accel = not args.no_accel and torch.accelerator.is_available()
    use_cuda = True if torch.cuda.is_available() else False

    torch.manual_seed(args.seed)

    if use_cuda:
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"Using device: {device}")

    kwargs = {'num_workers': 1, 'pin_memory': True} if use_cuda else {}
    if args.dataset == 'mnist':
        os.makedirs("../data/mnist", exist_ok=True)
        dataset_train = datasets.MNIST('../data/mnist', train=True, download=True,
                        transform=transforms.Compose(
                    [transforms.Resize(args.img_size), transforms.ToTensor(), transforms.Normalize([0.5], [0.5])]
                ))
        dataset_test = datasets.MNIST('../data/mnist', train=False, download=True,
                        transform=transforms.Compose(
                    [transforms.Resize(args.img_size), transforms.ToTensor(), transforms.Normalize([0.5], [0.5])]
                ))
    elif args.dataset == 'cifar10':
        os.makedirs("../data/cifar10", exist_ok=True)
        dataset_train = datasets.CIFAR10('../data/cifar10', train=True, download=True,
                        transform=transforms.Compose(
                    [transforms.Resize(args.img_size), transforms.ToTensor(), transforms.Normalize([0.5, 0.5, 0.5],
                                                                                                   [0.5, 0.5, 0.5])]
                ))
        dataset_test = datasets.CIFAR10('../data/cifar10', train=False, download=True,
                        transform=transforms.Compose(
                    [transforms.Resize(args.img_size), transforms.ToTensor(), transforms.Normalize([0.5, 0.5, 0.5],
                                                                                                   [0.5, 0.5, 0.5])]
                )) 
    else:
        os.makedirs("../data/cifar100", exist_ok=True)
        dataset_train = datasets.CIFAR100('../data/cifar100', train=True, download=True,
                        transform=transforms.Compose(
                    [transforms.Resize(args.img_size), transforms.ToTensor(), transforms.Normalize([0.5], [0.5])]
                ))
        dataset_test = datasets.CIFAR100('../data/cifar100', train=False, download=True,
                        transform=transforms.Compose(
                    [transforms.Resize(args.img_size), transforms.ToTensor(), transforms.Normalize([0.5], [0.5])]
                ))            
    
    chaotic_train = ChaoticBlockDataset(
        dataset_train,
        P=2,Q=2,  # 2，4，8
        x0=0.3,y0=0.5,theta=0.7
    )
    train_loader = torch.utils.data.DataLoader(
        chaotic_train,
        batch_size=args.batch_size, shuffle=True, **kwargs)
    
    chaotic_test = ChaoticBlockDataset(
        dataset_test,
        P=2,Q=2,  # 2，4，8
        x0=0.3,y0=0.5,theta=0.7
    )
    test_loader = torch.utils.data.DataLoader(
        chaotic_test,
        batch_size=args.batch_size, shuffle=True, **kwargs)

    model = VAE(args.channels, args.latent_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    ckpt_dir = "results/vae/checkpoints_m"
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

        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        start_epoch = checkpoint['epoch'] + 1
        print(f"from epoch {start_epoch} to train")
    else:
        print("not exit checkpoint，start train")

    for epoch in range(start_epoch, args.epochs):
        perm = train(model, epoch, device)
        test(model, epoch, device, chaotic_test)
        with torch.no_grad():
            B = perm.shape[0]
            sample = torch.randn(B, args.latent_dim).to(device)
            # sample = model.decode(sample).cpu()
            # save_image(sample.view(64, 1, 28, 28)[:25],
            #            'results/vae/images_t/sample_' + str(epoch) + '.png', nrow=5)
            # sample = model.sample(args.sample_num, device)
            sample = model.decode(sample)

            # 恢复原图顺序
            H_b = sample.shape[2] // chaotic_test.P
            W_b = sample.shape[3] // chaotic_test.Q
            inverse_perm = torch.argsort(perm, dim=1) 
            gen_imgs = sample.view(B, args.channels, args.img_size, args.img_size)
            blocks = split_blocks(gen_imgs, chaotic_test.P, chaotic_test.Q)
            # print(f"sample={sample.device}")
            # print(f"gen_imgs={gen_imgs.device}")
            # print(f"blocks.device={blocks.device}")
            # print(f"inverse_perm={inverse_perm.device}")
            print(f"gen_imgs={gen_imgs.shape}")
            print(f"blocks={blocks.shape}")
            print(f"perm={perm.shape}")
            print(f"inverse_perm={inverse_perm.shape}")
            blocks_restored = blocks.gather(
                2,
                inverse_perm.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
                .expand(-1, args.channels, -1, chaotic_test.P, chaotic_test.Q)
            )
            print(f"blocks_restored={blocks_restored.device}")      
            print(f"blocks_restored={blocks_restored.shape}")      


            gen_imgs_restored = (
                blocks_restored
                .view(B, args.channels, H_b, W_b, chaotic_test.P, chaotic_test.Q)
                .permute(0, 1, 2, 4, 3, 5)
                .contiguous()
                .view(B, args.channels, args.img_size, args.img_size)
            )  
            
            save_image(gen_imgs_restored[:25],
                       'results/vae/images_t_m/sample_' + str(epoch) + '.png', nrow=5, normalize=True)

        if (epoch+1) % args.save_interval == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, f"/root/lanyun-tmp/BlockShuffle/results/vae/checkpoints/checkpoint_epoch_{epoch+1}.pth")    