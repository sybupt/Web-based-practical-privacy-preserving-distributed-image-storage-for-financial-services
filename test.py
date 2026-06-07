import numpy as np
from Model.chaotic import ChaoticGenerator, generate_position_encoding
import torch


matrix = np.zeros((8, 8))

k = 0
for i in range(8):
    for j in range(8):
        matrix[i][j] = k
        k += 1
print(f"matrix={matrix}")

H, W = matrix.shape[0], matrix.shape[1]
P = 2
Q = 2
H_b = int(np.ceil(H / P))
W_b = int(np.ceil(W / Q))
H_pad = H_b * P
W_pad = W_b * Q

# chaotic
x0 = 0.3
y0 = 0.5
theta = 0.7
N_blocks = H_b * W_b
chaotic = ChaoticGenerator(N_blocks, x0, y0, theta)
u_seq, v_seq = chaotic.generate()
s_seq = u_seq + v_seq


# blocks
blocks = []
for i in range(H_b):
    for j in range(W_b):
        block = matrix[i*P:(i+1)*P, j*Q:(j+1)*Q]
        blocks.append(block)
blocks = np.array(blocks)  # (H_b*W_b, C, P, Q)

# re-arrange block
perm = np.argsort(s_seq)
print(f"perm={perm}")
blocks_shuffled = blocks[perm]
print(f"blocks_shuffled={blocks_shuffled}")

# block shuffle image
img_shuffled = np.zeros((H_pad, W_pad), dtype=np.float32)
for idx_new, block in enumerate(blocks_shuffled):
    i_new = idx_new // W_b
    j_new = idx_new % W_b
    img_shuffled[i_new*P:(i_new+1)*P,
                    j_new*Q:(j_new+1)*Q] = block

perm_tensor = torch.tensor(perm, dtype=torch.long)  # 返回 perm

inverse_perm = torch.argsort(perm_tensor.type(torch.long))

print(f"inverse_perm={inverse_perm}")
blocks_shuffled = []
for i in range(H_b):
    for j in range(W_b):
        block = img_shuffled[i*P:(i+1)*P, j*Q:(j+1)*Q]
        blocks_shuffled.append(block)
blocks_shuffled = np.array(blocks_shuffled)  # (H_b*W_b, C, P, Q)

# 使用 inverse_perm 恢复到原图块顺序
blocks_restored = np.zeros_like(blocks_shuffled)
for i in range(len(blocks_shuffled)):
    blocks_restored[i] = blocks_shuffled[inverse_perm[i]]

# 拼回图片
img_o = np.zeros((H_pad, W_pad), dtype=np.float32)
for idx, block in enumerate(blocks_restored):
    i = idx // W_b
    j = idx % W_b
    img_o[i*P:(i+1)*P, j*Q:(j+1)*Q] = block

print(f"img_o={img_o}")

# position encoding
pos_enc = generate_position_encoding(H,W,4)
print(f"pos_enc={pos_enc}")
print(f"pos_enc={pos_enc.shape}")
pos_blocks = []
for i in range(H_b):
    for j in range(W_b):
        pos_block = pos_enc[i*P:(i+1)*P, j*Q:(j+1)*Q,:]
        pos_blocks.append(pos_block)
print(f"pos_blocks={len(pos_blocks),pos_blocks[0].shape}")
pos_blocks = np.array(pos_blocks)  # (H_b*W_b,  P, Q, C)

pos_blocks_shuffled = pos_blocks[perm]
pos_enc_shuffled = np.zeros((H, W, 4), dtype=np.float32)
for idx_new, block in enumerate(pos_blocks_shuffled):
    i_new = idx_new // W_b
    j_new = idx_new % W_b
    pos_enc_shuffled[i_new*P:(i_new+1)*P,
                        j_new*Q:(j_new+1)*Q,:] = block
print(f"pos_enc_shuffled={pos_enc_shuffled}")