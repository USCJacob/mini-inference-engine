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

Prefix caching：多个请求的 block_table 可以指向同一个物理块
    A.block_table = [7, 2, 5]      A、B 的前 8 个 token 一样
    B.block_table = [7, 2, 9]      → 共用物理块 7、2，只算一次、只存一份
  ref_count[块]    几个请求正在用这个块；减到 0 才回到 free_blocks
  hash_to_block    "从开头到这一块为止的全部 token" → 物理块。只登记写满的块
  free_blocks      ref_count == 0 的块，按"最久没用"排在前面（LRU）。
                   里面的块可能还留着旧内容、还在 hash_to_block 里——
                   被别人命中就捞回来复用；真要分配新块时才把它清出缓存
"""
import torch


def block_hashes(token_ids, block_size):
    """
    每个写满的块一个哈希，最后不满的块不算。
    哈希要把前面所有块串进来：token 的 K/V 取决于它前面的全部 token，
    同样 4 个 token，前文不同，KV 也不同，不能共用。
        例：block_size=2，[1,2,3,4,5] → [h0, h1]
            h0 = hash((None, (1, 2)))
            h1 = hash((h0,   (3, 4)))      5 所在的块没写满，不算
    """
    hashes = []
    parent = None                                  # 第 0 块没有"上一块"
    for i in range(len(token_ids) // block_size):  # 整除：最后不满的块自动丢掉
        block = tuple(token_ids[i * block_size:(i + 1) * block_size])   # list 不能哈希，转 tuple
        parent = hash((parent, block))             # 把上一块的哈希串进来
        hashes.append(parent)
    return hashes


class BlockManager:
    def __init__(self, num_blocks, block_size, enable_prefix_cache=False):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.enable_prefix_cache = enable_prefix_cache
        self.free_blocks = list(range(num_blocks))   # ref_count == 0 的块，前面的最久没用
        self.ref_count = [0] * num_blocks
        self.hash_to_block = {}                      # 块哈希 → 物理块
        self.block_hash = {}                         # 物理块 → 块哈希（反查，淘汰时用）

    @property
    def num_free(self):
        """能拿来分配的块数（包括还留着缓存内容、但没人用的块）。"""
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
            req.block_table.append(self._pop_free_block())

    def _pop_free_block(self):
        """拿一个空闲块给新内容用：取最久没用的；它要是还在缓存里，先把它除名。"""
        block = self.free_blocks.pop(0)
        h = self.block_hash.pop(block, None)
        if h is not None:
            del self.hash_to_block[h]
        self.ref_count[block] = 1
        return block

    def free(self, req):
        """
        请求不用这些块了：引用计数减一，减到 0 才放回 free_blocks。
        块里的内容不清空——留着给以后的请求命中。
        倒序放回：同一条前缀链，尾巴先被淘汰（头没了，后面的块也就再也命中不了）。
        """
        for block in reversed(req.block_table):
            self.ref_count[block] -= 1
            if self.ref_count[block] == 0:
                self.free_blocks.append(block)
        req.block_table = []

    # ---------------- prefix caching ----------------

    def match_prefix(self, req):
        """
        req 刚进入 running、还没有任何块时调用：沿着它的 token 一块一块查缓存，
        命中的块直接放进 req.block_table，num_computed 跳到命中的位置。
        返回命中的 token 数。
        """
        if not self.enable_prefix_cache:
            return 0
        # 至少留 1 个 token 不命中：否则这一轮没有 token 要算，拿不到 logits，采样不出下一个 token
        max_blocks = (req.num_tokens - 1) // self.block_size
        prefix = []                                          # 命中的物理块号
        for h in block_hashes(req.token_ids, self.block_size)[:max_blocks]:
            block = self.hash_to_block.get(h)                # 哈希 → 物理块，查不到是 None
            if block is None:
                break                                        # 链断了，后面不可能再命中
            prefix.append(block)
        for block in prefix:
            if self.ref_count[block] == 0:
                self.free_blocks.remove(block)               # 从"没人用"捞回来
            self.ref_count[block] += 1
            req.block_table.append(block)
        req.num_computed = len(prefix) * self.block_size     # 写到请求身上，不是局部变量
        return req.num_computed

    def cache_full_blocks(self, req):
        """每轮算完后调用：把 req 已经写满的块登记进 hash_to_block，供后来的请求命中。"""
        if not self.enable_prefix_cache:
            return
        num_full = req.num_computed // self.block_size       # KV 已经写满的块数
        hashes = block_hashes(req.token_ids[:num_full * self.block_size], self.block_size)
        for block, h in zip(req.block_table, hashes):        # 第 i 个物理块 ↔ 第 i 个哈希
            if block in self.block_hash:
                continue                                     # 这块之前登记过了
            if h in self.hash_to_block:
                continue                                     # 别的块已经存了同样的内容
            self.hash_to_block[h] = block                    # 正向：哈希 → 块（match_prefix 用）
            self.block_hash[block] = h                       # 反向：块 → 哈希（淘汰时用）


class KVPool:
    def __init__(self, num_layers, num_blocks, block_size, num_heads, head_dim,
                 dtype=torch.float32, device="cpu"):
        shape = (num_blocks, block_size, num_heads, head_dim)
        # 一次性预分配，之后不再申请新内存（GPU 上就是显存里的一大块）
        self.k = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)]
        self.v = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)]
        self.block_size = block_size
        self.device = device

    @classmethod
    def for_model(cls, model, num_blocks, block_size):
        """和模型放在同一个 device、用同一个 dtype。"""
        return cls(model.num_layers, num_blocks, block_size, model.num_heads, model.head_dim,
                   dtype=model.dtype, device=model.device)

    @property
    def bytes(self):
        """KV cache 一共占多少字节（K 和 V，所有层）。"""
        return 2 * sum(t.numel() * t.element_size() for t in self.k)

    def write(self, layer, block_table, positions, k, v):
        """positions: [n]，k/v: [n, H, D]。按地址直接写入（高级索引，一次写 n 个）。"""
        table = torch.tensor(block_table, device=self.device)   # CPU → GPU 拷贝
        block_ids = table[positions // self.block_size]   # 逻辑块 → 物理块
        offsets = positions % self.block_size
        self.k[layer][block_ids, offsets] = k
        self.v[layer][block_ids, offsets] = v

    def read(self, layer, block_table, length):
        """返回前 length 个 token 的 K/V，各为 [length, H, D]。"""
        table = torch.tensor(block_table, device=self.device)   # CPU → GPU 拷贝
        # [块数, block_size, H, D] → 拼成一串 → 截掉最后一块没写满的部分
        k = self.k[layer][table].flatten(0, 1)[:length]
        v = self.v[layer][table].flatten(0, 1)[:length]
        return k, v
