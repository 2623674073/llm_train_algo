# RMSNorm 与 SwiGLU 学习笔记

> 源教程：[01_RMSNorm_Tutorial.ipynb](./01_RMSNorm_Tutorial.ipynb) · [02_SwiGLU_Activation.ipynb](./02_SwiGLU_Activation.ipynb)

## 1. 先建立整体认识

RMSNorm 和 SwiGLU 解决的是两个不同但相邻的问题：

- **RMSNorm：** 控制每个 token 的 hidden vector 的尺度，让后续子层接收到更稳定的输入。
- **SwiGLU：** 在 MLP 中用可学习门控筛选和变换信息，提高非线性表达能力。

它们在常见的 Pre-Norm Transformer block 中可以这样组合：

```text
x [B,T,D]
│
├─► RMSNorm ─► Attention ─► + x
│                            │
│                            h
│                            │
└──────────────────── h ─► RMSNorm ─► SwiGLU MLP ─► + h ─► output
```

用公式写就是：

$$
h = x + \operatorname{Attention}(\operatorname{RMSNorm}(x))
$$

$$
y = h + \operatorname{SwiGLU}(\operatorname{RMSNorm}(h))
$$

一句话记忆：**RMSNorm 先把输入“稳住”，SwiGLU 再决定信息“怎么通过”。** 两者都不改变 block 对外的形状，输入输出均为 $[B,T,D]$。

---

## 2. RMSNorm：只规范尺度，不重定中心

### 2.1 它解决什么问题

深层网络中的激活尺度可能不断变化，使矩阵乘法、激活函数和梯度传播变得不稳定。LayerNorm 会减去均值并除以标准差；RMSNorm 省略“减均值”，只使用均方根规范向量尺度。

教程把它解释为：大模型中间激活的均值通常接近 0，因此可以省去重定中心。更严谨地说，RMSNorm 的设计重点是保留**尺度归一化**、舍弃 **re-centering**；“均值接近 0”有助于理解，但不是实现公式额外检查的前提。

### 2.2 数学公式

对单个 token 的 hidden vector $x\in\mathbb{R}^{D}$：

$$
\operatorname{RMS}(x)
=\sqrt{\frac{1}{D}\sum_{i=1}^{D}x_i^2+\epsilon}
$$

$$
\operatorname{RMSNorm}(x)
=\frac{x}{\operatorname{RMS}(x)}\odot\gamma
$$

其中：

- $\epsilon$ 防止分母为 0，教程默认 `1e-6`；
- $\gamma\in\mathbb{R}^{D}$ 是可学习的逐元素缩放参数；
- 教程实现没有 bias；
- 归一化沿最后一维 `D` 进行，每个 token 独立计算。

### 2.3 张量形状

设输入 `x.shape == [B, T, D]`：

| 操作 | 形状 | 说明 |
| --- | --- | --- |
| `x.pow(2)` | `[B,T,D]` | 每个特征平方 |
| `.mean(dim=-1, keepdim=True)` | `[B,T,1]` | 每个 token 得到一个均方值 |
| `rsqrt(variance + eps)` | `[B,T,1]` | 计算倒数平方根 |
| `x * ...` | `[B,T,D]` | 通过广播完成归一化 |
| `* weight` | `[B,T,D]` | `weight.shape == [D]`，逐特征缩放 |

RMSNorm 不会混合不同 token，也不会改变 token 数量或 hidden size。

### 2.4 混合精度是实现重点

若直接在 FP16 中计算 $x^2$，较大的输入可能溢出。FP16 最大有限值约为 65504，而 $256^2=65536$ 已超出该范围。因此教程采用以下顺序：

1. 记住输入 dtype；
2. 将输入提升到 FP32；
3. 在 FP32 中计算平方、均值和倒数平方根；
4. 乘以可学习权重；
5. 把最终输出恢复为输入 dtype。

这体现了混合精度算子的通用原则：**敏感的归约计算用高精度，接口输出再恢复目标精度。**

### 2.5 最小实现

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x if x.dtype == torch.float32 else x.float()
        mean_square = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        return x_fp32 * torch.rsqrt(mean_square + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight.to(x.dtype)
        return (weight * self._norm(x)).to(x.dtype)
```

这里与教程实现保持一致：先把 `weight` 对齐到输入 dtype，归一化分支则在 FP32 中计算，乘法完成后再统一恢复到 `x.dtype`。

### 2.6 RMSNorm 与 LayerNorm 对比

| 维度 | LayerNorm | RMSNorm |
| --- | --- | --- |
| 是否减均值 | 是 | 否 |
| 尺度统计量 | 方差/标准差 | 均方根 |
| 可学习缩放 | 有 | 有 |
| 教程中的 bias | 常见实现可有 | 无 |
| 输入输出形状 | 不变 | 不变 |
| 核心取舍 | 同时重定中心和缩放 | 用更简洁的计算规范尺度 |

---

## 3. SwiGLU：让 MLP 学会选择信息

### 3.1 从普通 MLP 到门控 MLP

普通 Transformer MLP 常写成：

$$
\operatorname{MLP}(x)=W_{down}\,\phi(W_{up}x)
$$

它只有一条升维路径。GLU 引入两条升维分支：一条产生内容，另一条产生门控，两者逐元素相乘。SwiGLU 把门控分支的激活换成 Swish；当 $\beta=1$ 时，PyTorch 中对应 `SiLU`：

$$
\operatorname{SiLU}(z)=z\cdot\sigma(z)
$$

按照教程代码里的命名，SwiGLU MLP 为：

$$
g=W_{gate}x,\qquad u=W_{up}x
$$

$$
\operatorname{SwiGLU}(x)
=W_{down}\big(\operatorname{SiLU}(g)\odot u\big)
$$

直觉上：

- `up` 分支提供候选内容；
- `gate` 分支经过 SiLU 后决定各维度通过多少；
- 逐元素乘法把“内容”和“选择”结合起来；
- `down_proj` 再投影回原 hidden size。

### 3.2 张量形状

设输入为 `x.shape == [B,T,D]`，中间维度为 `I`：

```text
x [B,T,D]
│
├─ gate_proj ─► gate [B,T,I] ─► SiLU ┐
│                                     ├─ ⊙ ─► [B,T,I] ─► down_proj ─► [B,T,D]
└─ up_proj   ─► up   [B,T,I] ────────┘
```

门控乘法要求 `gate` 和 `up` 形状完全一致；`down_proj` 保证最终回到 `[B,T,D]`，从而可以与 residual 相加。

公式常把投影矩阵写成 $D\times I$；PyTorch 的 `nn.Linear(D, I)` 则把权重存为 `[I,D]`，前向计算等价于乘 $W^\mathsf{T}$。这是数学记号与代码参数形状的表示差异，不是两个不同的运算。

### 3.3 为什么中间维度约为 $\frac{8}{3}D$

标准 MLP 若中间维度是 $4D$，忽略 bias 后参数量约为：

$$
D\cdot4D+4D\cdot D=8D^2
$$

SwiGLU 有 `gate`、`up`、`down` 三个投影。若中间维度为 $I$，参数量约为：

$$
D\cdot I+D\cdot I+I\cdot D=3DI
$$

为了大致对齐参数量：

$$
3DI=8D^2\quad\Rightarrow\quad I=\frac{8}{3}D
$$

实际实现还会把 `I` 向上对齐到硬件和张量并行友好的倍数：

```python
def calculate_intermediate_size(hidden_size: int, multiple_of: int = 256) -> int:
    raw_size = int(hidden_size * 8 / 3)
    return ((raw_size + multiple_of - 1) // multiple_of) * multiple_of
```

例如 `D=4096`：

- 理论整数值：`int(4096 * 8 / 3) = 10922`；
- 向上对齐到 256 的倍数：`11008`；
- 参数量：`3 * 4096 * 11008 = 135,266,304`，因对齐而略高于标准 MLP 的 `134,217,728`。

### 3.4 为什么融合 gate 和 up 投影

朴素实现会分别调用 `gate_proj(x)` 和 `up_proj(x)`。二者输入完全相同，分开执行会重复读取 `x`。教程使用一个融合投影：

```text
gate_up_proj: D -> 2I
                 │
                 └─ chunk(2, dim=-1) ─► gate [I], up [I]
```

这样可以用一次线性投影同时产生两条分支，然后沿最后一维切分。在真实 GPU 框架中，这种布局也更利于进一步做算子融合和减少访存开销。

### 3.5 最小实现

```python
class SwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_up_proj = nn.Linear(
            hidden_size, 2 * intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(
            intermediate_size, hidden_size, bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = self.gate_up_proj(x)
        gate, up = torch.chunk(gate_up, chunks=2, dim=-1)
        hidden = F.silu(gate) * up
        return self.down_proj(hidden)
```

注意：SwiGLU 不是一个像 ReLU 那样的单输入激活函数，而是由**两条投影、门控乘法和输出投影**共同组成的 MLP 结构。

---

## 4. 把两者组装成一个 Pre-Norm FFN 子层

下面的代码展示两份教程的直接连接方式：先用 RMSNorm 稳定输入，再经过 SwiGLU MLP，最后做 residual add。

```python
class PreNormSwiGLUBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.norm = RMSNorm(hidden_size, eps=eps)
        self.mlp = SwiGLUMLP(hidden_size, intermediate_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(self.norm(x))
```

形状检查：

```python
hidden_size = 64
intermediate_size = calculate_intermediate_size(hidden_size, multiple_of=16)
block = PreNormSwiGLUBlock(hidden_size, intermediate_size)

x = torch.randn(2, 10, hidden_size)
y = block(x)

assert intermediate_size == 176
assert y.shape == x.shape
assert torch.isfinite(y).all()
print(x.shape, "->", y.shape)
```

这段代码只表示 MLP 半边的 residual 子层；完整 Transformer block 通常还会在它前面放置一个独立的 Pre-Norm Attention residual 子层。

---

## 5. 两者的共同设计思想

### 5.1 对外保持形状，对内改善计算

- RMSNorm：`[B,T,D] -> [B,T,D]`，内部做最后一维归一化。
- SwiGLU：`[B,T,D] -> [B,T,I] -> [B,T,D]`，内部升维、门控、降维。
- residual add 要求子层最终返回 `[B,T,D]`。

### 5.2 数学正确只是第一步

两份教程都强调工程实现：

- RMSNorm 的关键工程点是 **FP32 upcasting**，避免半精度平方和归约不稳定；
- SwiGLU 的关键工程点是 **维度对齐和 gate/up 融合投影**，兼顾参数预算、硬件利用率和访存。

### 5.3 都适合进一步做算子融合

RMSNorm 由平方、归约、`rsqrt` 和逐元素乘法组成；SwiGLU 由投影、SiLU、逐元素乘法和输出投影组成。它们都包含多个连续的小算子，因此是 GPU kernel fusion 的典型优化对象。

---

## 6. 常见错误清单

### RMSNorm

1. **沿错误维度求均值**：应使用 `dim=-1`，而不是跨 batch 或 sequence 维。
2. **漏掉 `keepdim=True`**：会让广播语义变得错误或难以理解。
3. **直接在 FP16 中平方**：可能产生 `inf`，随后扩散成 `NaN`。
4. **忘记 `eps`**：全零或极小输入会导致除零或数值放大。
5. **把 RMSNorm 写成 LayerNorm**：RMSNorm 不减均值。
6. **输出 dtype 不一致**：内部可用 FP32，最终应恢复输入 dtype。
7. **多加 bias**：本教程的 RMSNorm 只有缩放参数 `weight`。

### SwiGLU

1. **只建一个升维投影**：SwiGLU 需要 gate 和 up 两条分支。
2. **切分维度错误**：融合结果应在最后一维 `dim=-1` 上一分为二。
3. **激活错分支**：教程公式为 `SiLU(gate) * up`。
4. **用加法合并分支**：门控依赖逐元素乘法 `*`，不是 `+`。
5. **忘记降维**：门控结果仍是 `[B,T,I]`，需要回到 `[B,T,D]`。
6. **仍使用 `4D` 中间维度却忽略参数膨胀**：三个投影下应重新核算参数预算。
7. **用向下对齐**：硬件倍数对齐通常需要 ceiling，而不是 floor。
8. **给融合投影错误的输出宽度**：必须是 `2 * intermediate_size`。

---

## 7. 建议动手实验

1. **验证 RMS 尺度**：暂时把 `weight` 固定为 1，检查归一化后每个 token 的 `mean(y.float().pow(2), dim=-1)` 是否接近 1。
2. **构造溢出输入**：用 FP16 创建包含 300 的输入，比较“直接平方”和“先转 FP32 再平方”的结果。
3. **验证独立 token 归一化**：只放大某一个 token，观察其他 token 的输出是否不受影响。
4. **对比 MLP 参数量**：分别计算标准 `4D` MLP 与对齐后的 SwiGLU 参数量。
5. **验证融合等价性**：把独立的 `gate_proj`、`up_proj` 权重拼进 `gate_up_proj`，比较两种实现输出。
6. **观察门控**：统计 `F.silu(gate)` 的分布，理解负值不会像 ReLU 一样被完全截断。
7. **组合验证**：对 `PreNormSwiGLUBlock` 做前向和反向传播，确认输入及所有参数都能获得有限梯度。

---

## 8. 自测题

1. RMSNorm 为什么使用 `mean(x**2)`，而不是 `var(x)`？
2. 为什么均方计算要保留最后一维？
3. 内部使用 FP32 后，为什么还要把输出恢复为输入 dtype？
4. RMSNorm 是否会混合不同 token 的信息？
5. `SiLU(gate) * up` 中两条分支分别承担什么角色？
6. 标准 `4D` MLP 为什么对应约 $8D^2$ 个参数？
7. SwiGLU 的中间维度为什么约为 $8D/3$？
8. `D=4096` 且对齐倍数为 256 时，为什么中间维度是 11008？
9. 融合 `gate_up_proj` 后，输出维度为什么必须是 `2I`？
10. 为什么 Pre-Norm SwiGLU 子层可以与输入直接做 residual add？

<details>
<summary>参考答案</summary>

1. RMSNorm 不做中心化，只用均方根衡量并规范向量尺度。
2. 保持结果为 `[B,T,1]`，便于沿 hidden dimension 广播。
3. 兼顾归约稳定性与模型的混合精度接口、显存及后续算子需求。
4. 不会；它只沿每个 token 自己的最后一维计算。
5. `up` 提供候选内容，`gate` 经过 SiLU 后调节内容通过的程度。
6. 升维和降维各约 `4D²`，合计 `8D²`。
7. 令三个投影的参数量 `3DI` 与 `8D²` 对齐，可得 `I=8D/3`。
8. `int(4096*8/3)=10922`，再向上取到最近的 256 倍数得到 11008。
9. 一次投影需要同时容纳形状均为 `[B,T,I]` 的 gate 和 up。
10. RMSNorm 和完整 SwiGLU MLP 最终都保持/恢复 `[B,T,D]`。

</details>

---

## 9. 最后带走的五句话

1. RMSNorm 在最后一维上用均方根规范尺度，但不减均值。
2. RMSNorm 的核心工程细节是：平方与归约用 FP32，最后恢复输入 dtype。
3. SwiGLU 用 `SiLU(gate) * up` 显式学习“哪些内容应该通过”。
4. 三投影结构使中间维度从标准 MLP 的 `4D` 调整到约 `8D/3`，再按硬件倍数向上对齐。
5. 在 Pre-Norm Transformer 中，RMSNorm 负责稳定子层输入，SwiGLU 负责变换和筛选特征，residual 负责保留原始信息路径。
