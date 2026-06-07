import numpy as np
import torch
from torch.utils.data import Dataset

def generate_position_encoding(height, width, channels=64):
    """
    return (H, W, channels)
    """
    assert channels % 4 == 0, "channels must be divisible by 4"

    y = torch.linspace(0, 1, height).unsqueeze(1).repeat(1, width)  # (H, W)
    x = torch.linspace(0, 1, width).unsqueeze(0).repeat(height, 1) # (H, W)

    freqs = torch.exp(
        -np.log(10000) * torch.arange(0, channels // 4).float() / (channels // 4)
    )

    pos_enc = []

    for f in freqs:
        pos_enc.append(torch.sin(x * f))
        pos_enc.append(torch.cos(x * f))
        pos_enc.append(torch.sin(y * f))
        pos_enc.append(torch.cos(y * f))

    pos_encoding = torch.stack(pos_enc, dim=-1)  # (H, W, channels)
    return pos_encoding


class ChaoticGenerator:
    def __init__(self, N, x0=0.3, y0=0.5, theta=0.7):
        self.N = N
        self.x0 = x0
        self.y0 = y0
        self.theta = theta

    def generate(self):
        """ """
        x = np.zeros(self.N)
        y = np.zeros(self.N)

        x[0], y[0] = self.x0, self.y0

        for i in range(self.N - 1):
            x[i + 1] = np.sin(
                np.pi
                * (
                    4 * self.theta * x[i] * (1 - x[i])
                    + (1 - self.theta) * np.sin(np.pi * y[i])
                )
            )
            y[i + 1] = np.sin(
                np.pi
                * (
                    4 * self.theta * y[i] * (1 - y[i])
                    + (1 - self.theta) * np.sin(np.pi * x[i + 1])
                )
            )
        # normalize [0,1]
        x = (x + 1) / 2
        y = (y + 1) / 2

        return x, y


class ChaoticBlockDataset(Dataset):
    def __init__(self, dataset, P=8, Q=8, x0=0.3, y0=0.5, theta=0.7):
        self.dataset = dataset
        self.P = P
        self.Q = Q
        self.x0 = x0
        self.y0 = y0
        self.theta = theta

        sample_img, _ = dataset[0]
        H, W = sample_img.shape[-2:]
        self.pos_enc = generate_position_encoding(H,W,4)

        H_b = int(np.ceil(H / P))
        W_b = int(np.ceil(W / Q))
        N_blocks = H_b * W_b

        chaotic = ChaoticGenerator(N_blocks, x0, y0, theta)
        u_seq, v_seq = chaotic.generate()
        s_seq = u_seq + v_seq

        self.perm = np.argsort(s_seq)
        self.inverse_perm = np.argsort(self.perm)        

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, label = self.dataset[idx]  # PIL Image
        if isinstance(img, torch.Tensor):
            img = img.numpy()
        else:
            img = np.array(img) / 255.0

        if img.ndim == 2:
            img = img[np.newaxis, :, :]  # 灰度图 -> (1,H,W)
        elif img.ndim == 3:
            if img.shape[2] in [1,3]:  # HWC -> CHW
                img = img.transpose(2, 0, 1)
        C, H, W = img.shape

        # padding
        H_b = int(np.ceil(H / self.P))
        W_b = int(np.ceil(W / self.Q))
        H_pad = H_b * self.P
        W_pad = W_b * self.Q

        img_pad = np.zeros((C, H_pad, W_pad), dtype=img.dtype)
        img_pad[:, :H, :W] = img

        # blocks
        blocks = []
        for i in range(H_b):
            for j in range(W_b):
                block = img_pad[:, i*self.P:(i+1)*self.P, j*self.Q:(j+1)*self.Q]
                blocks.append(block)
        blocks = np.array(blocks)  # (H_b*W_b, C, P, Q)


        # # chaotic sequense
        # N_blocks = H_b * W_b
        # chaotic = ChaoticGenerator(N_blocks, self.x0, self.y0, self.theta)
        # u_seq, v_seq = chaotic.generate()

        # s_seq = u_seq + v_seq

        # # re-arrange block
        # perm = np.argsort(s_seq)
        # blocks_shuffled = blocks[perm]
        blocks_shuffled = blocks[self.perm]

        # print(f"s_seq={s_seq}")
        # print(f"perm={perm}")
        # block shuffle image
        img_shuffled = np.zeros((C, H_pad, W_pad), dtype=np.float32)
        for idx_new, block in enumerate(blocks_shuffled):
            i_new = idx_new // W_b
            j_new = idx_new % W_b
            img_shuffled[:, i_new*self.P:(i_new+1)*self.P,
                            j_new*self.Q:(j_new+1)*self.Q] = block

        # position encoding
        # pos_enc = generate_position_encoding(H,W,4) 
        
        pos_blocks = []
        for i in range(H_b):
            for j in range(W_b):
                # pos_block = pos_enc[i*self.P:(i+1)*self.P, j*self.Q:(j+1)*self.Q,:]
                pos_block = self.pos_enc[i*self.P:(i+1)*self.P, j*self.Q:(j+1)*self.Q,:]
                pos_blocks.append(pos_block)
        pos_blocks = np.array(pos_blocks)  # (H_b*W_b,  P, Q, C)

   
        # pos_blocks_shuffled = pos_blocks[perm]
        pos_blocks_shuffled = pos_blocks[self.perm]

        pos_enc_shuffled = np.zeros((H, W, 4), dtype=np.float32)
        for idx_new, block in enumerate(pos_blocks_shuffled):
            i_new = idx_new // W_b
            j_new = idx_new % W_b
            pos_enc_shuffled[i_new*self.P:(i_new+1)*self.P,
                             j_new*self.Q:(j_new+1)*self.Q,:] = block
                    
        pos_tensor = torch.tensor(pos_enc_shuffled.transpose(2,0,1), dtype=torch.float32) #HW4 -->4HW
        img_tensor = torch.tensor(img_shuffled, dtype=torch.float32)  # (C,H_pad,W_pad)
        # perm_tensor = torch.tensor(perm, dtype=torch.long)  # 返回 perm
        perm_tensor = torch.tensor(self.perm, dtype=torch.long)  # 返回 perm
        
        # inverse_perm = torch.argsort(perm_tensor.type(torch.long)) 
        # print(f"inverse_perm={inverse_perm}")
        blocks_shuffled = []
        for i in range(H_b):
            for j in range(W_b):
                block = img_shuffled[:, i*self.P:(i+1)*self.P, j*self.Q:(j+1)*self.Q]
                blocks_shuffled.append(block)
        blocks_shuffled = np.array(blocks_shuffled)  # (H_b*W_b, C, P, Q)

        # 使用 inverse_perm 恢复到原图块顺序
        blocks_restored = np.zeros_like(blocks_shuffled)
        for i in range(len(blocks_shuffled)):
            # blocks_restored[i] = blocks_shuffled[inverse_perm[i]]
            blocks_restored[i] = blocks_shuffled[self.inverse_perm[i]]

        # 拼回图片
        img_o = np.zeros((C, H_pad, W_pad), dtype=np.float32)
        for idx, block in enumerate(blocks_restored):
            i = idx // W_b
            j = idx % W_b
            img_o[:, i*self.P:(i+1)*self.P, j*self.Q:(j+1)*self.Q] = block
        
        img_o_tensor = torch.tensor(img_o, dtype=torch.float32)  # (C,H_pad,W_pad)
                            
        return img_tensor, pos_tensor, label, perm_tensor, img_o_tensor

