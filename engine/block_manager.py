"""
PagedAttention 的两块"内存管理"：

  KVPool       物理存储。每层预先分配一大块：[num_blocks, block_size, H, D]
  BlockManager 记账。哪些块空闲、每个请求用了哪些块（block_table）

例子（block_size=4）：
    某请求 block_table = [7, 2]
    它的第 0~3 个 token 存在 7 号块，第 4~7 个 token 存在 2 号块
    第 5 个 token → block_table[5 // 4] = 2 号块，块内偏移 5 % 4 = 1

和操作系统的虚拟内存一样：逻辑上连续（token 0,1,2,...），物理上可以分散。
"""
import torch


class BlockManager:
    def __init__(self, num_blocks, block_size):
        self.block_size = block_size
        self.free_blocks = list(range(num_blocks))   # 空闲的物理块编号

    @property
    def num_free(self):
        return len(self.free_blocks)

    def blocks_needed(self, req, n):
        """
        req 已经存了 req.num_computed 个 token，占用 len(req.block_table) 个块。
        如果这一轮再写 n 个 token，还需要再申请几个新块？

        例：block_size=4，num_computed=5，block_table 有 2 块（能放 8 个）
            n=3 → 总共 8 个，2 块够用 → 0
            n=4 → 总共 9 个，需要 3 块 → 1
        """
        # TODO(1): 算出总共需要几块（向上取整），减去已经有的块数

        total =  req.num_computed + n
        need = (total + self.block_size - 1) // self.block_size
        return max(0, need - len(req.block_table))


    def can_allocate(self, req, n):
        return self.blocks_needed(req, n) <= self.num_free

    def allocate(self, req, n):
        """从空闲列表里取出需要的块，追加到 req.block_table 末尾。"""
        # TODO(2): 调用 blocks_needed，从 self.free_blocks 里 pop 出相应数量的块
        for _ in range(self.blocks_needed(req, n)):
            req.block_table.append(self.free_blocks.pop())
        


    def free(self, req):
        """请求结束：把它的块全部还回空闲列表，并清空 block_table。"""
        # TODO(3)
        self.free_blocks.extend(req.block_table)
        req.block_table = []


class KVPool:
    def __init__(self, num_layers, num_blocks, block_size, num_heads, head_dim,
                 dtype=torch.float32):
        shape = (num_blocks, block_size, num_heads, head_dim)
        # 一次性预分配好，之后不再申请新显存（对比之前每步 torch.cat）
        self.k = [torch.zeros(shape, dtype=dtype) for _ in range(num_layers)]
        self.v = [torch.zeros(shape, dtype=dtype) for _ in range(num_layers)]
        self.block_size = block_size

    def write(self, layer, block_table, positions, k, v):
        """
        把一个请求的新 K/V 写进池子。
            positions: [n]       这些 token 在请求里的位置
            k, v:      [n, H, D]

        提示：
            block_ids = 每个 position 落在哪个物理块
            offsets   = 每个 position 在块内的偏移
            然后 self.k[layer][block_ids, offsets] = k   （高级索引，一次写 n 个）
        """
        # TODO(4)
        table = torch.tensor(block_table)
        block_ids = table[positions // self.block_size]
        offsets = positions % self.block_size
        self.k[layer][block_ids, offsets] = k
        self.v[layer][block_ids, offsets] = v

    def read(self, layer, block_table, length):
        """
        读出一个请求前 length 个 token 的 K/V，返回各为 [length, H, D]。

        提示：
            self.k[layer][block_table] 会得到 [num_blocks_of_req, block_size, H, D]
            把前两维合并成 [num_blocks_of_req * block_size, H, D]，再取前 length 个
            （最后一块可能没写满，后面是垃圾数据，所以要截断）
        """
        # TODO(5)
        table = torch.tensor(block_table)
        k = self.k[layer][table].flatten(0, 1)[:length]
        v = self.v[layer][table].flatten(0, 1)[:length]
        return k, v

