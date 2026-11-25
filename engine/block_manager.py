"""
PagedAttention 的内存管理，分成两部分：

  BlockManager  记账：哪些物理块空闲、每个请求用了哪些块（req.block_table）
  KVPool        存储：每层预先分配一大块 [num_blocks, block_size, H, D]

逻辑块 vs 物理块（block_size=4）：
    req.block_table = [7, 2]
    逻辑块 0（token 0~3）存在物理块 7，逻辑块 1（token 4~7）存在物理块 2
    token 5 → 物理块 block_table[5 // 4] = 2，块内偏移 5 % 4 = 1

和操作系统的虚拟内存一样：逻辑上连续，物理上可以分散。
所有层共用同一个 block_table：物理块 7 在每一层的池子里都属于这个请求。
"""
import torch


class BlockManager:
    def __init__(self, num_blocks, block_size):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free_blocks = list(range(num_blocks))   # 空闲的物理块编号

    @property
    def num_free(self):
        return len(self.free_blocks)

    def blocks_needed(self, req, n):
        """
        req 再写 n 个 token，还要申请几个新块。
        例：block_size=4，num_computed=5，已有 2 块 → n=3 时 0 块，n=4 时 1 块
        """
        total = req.num_computed + n
        need = (total + self.block_size - 1) // self.block_size   # 向上取整
        return max(0, need - len(req.block_table))

    def can_allocate(self, req, n):
        return self.blocks_needed(req, n) <= self.num_free

    def allocate(self, req, n):
        for _ in range(self.blocks_needed(req, n)):
            req.block_table.append(self.free_blocks.pop())

    def free(self, req):
        self.free_blocks.extend(req.block_table)
        req.block_table = []


class KVPool:
    def __init__(self, num_layers, num_blocks, block_size, num_heads, head_dim,
                 dtype=torch.float32):
        shape = (num_blocks, block_size, num_heads, head_dim)
        # 一次性预分配，之后不再申请新内存
        self.k = [torch.zeros(shape, dtype=dtype) for _ in range(num_layers)]
        self.v = [torch.zeros(shape, dtype=dtype) for _ in range(num_layers)]
        self.block_size = block_size

    @classmethod
    def for_model(cls, model, num_blocks, block_size):
        return cls(model.num_layers, num_blocks, block_size, model.num_heads, model.head_dim)

    def write(self, layer, block_table, positions, k, v):
        """positions: [n]，k/v: [n, H, D]。按地址直接写入（高级索引，一次写 n 个）。"""
        table = torch.tensor(block_table)
        block_ids = table[positions // self.block_size]   # 逻辑块 → 物理块
        offsets = positions % self.block_size
        self.k[layer][block_ids, offsets] = k
        self.v[layer][block_ids, offsets] = v

    def read(self, layer, block_table, length):
        """返回前 length 个 token 的 K/V，各为 [length, H, D]。"""
        table = torch.tensor(block_table)
        # [块数, block_size, H, D] → 拼成一串 → 截掉最后一块没写满的部分
        k = self.k[layer][table].flatten(0, 1)[:length]
        v = self.v[layer][table].flatten(0, 1)[:length]
        return k, v
