# DL_FRS 项目下一阶段实施规划

> 基于现有 DL_FRS 项目（深度学习联邦推荐系统攻击与防御框架），围绕三个核心任务：引入最新攻击、引入最新防御、实现基于子图异常的投毒行为检测与刻画。
> 本文档聚焦"怎么做"——具体到代码层面的实施路径、模块设计、文件修改计划。

---

## 一、项目现状总览

### 1.1 现有架构

```
DL_FRS/
├── data.py              # 数据加载
├── parse.py             # 参数配置
├── client.py            # 客户端（正常/防御）
├── attack.py            # 攻击客户端（A-hum, A-ra, PipAttack, PIECKUEA, PIECKIPE）
├── server.py            # 服务端（聚合+防御）
├── defense.py           # 通用FL防御（Krum, Median等）
├── eval.py              # 评估指标
├── main.py              # 主实验流程
├── Data/                # 数据集
│   ├── ML-100K/
│   ├── AZ/
│   ├── EP/
│   └── LT/
└── Attack/
    └── FedRecAttack/    # FedRecAttack 攻击 (独立实现)
```

### 1.2 现有攻击

| 攻击 | 类型 | 实现位置 | 备注 |
|------|------|---------|------|
| A-hum / A-ra | 针对性投毒 | `attack.py:AttackClient` | 伪造用户，embedding 对齐 |
| FedRecAttack | 针对性投毒 | `Attack/FedRecAttack/` | 独立中心+客户端 |
| PipAttackEB | 针对性投毒 | `attack.py:PipAttackEB` | user embedding 优化 |
| PIECKUEA | 针对性投毒 | `attack.py:PIECKUEA` | 用户嵌入近似 |
| PIECKIPE | 针对性投毒 | `attack.py:PIECKIPE` | 流行物品嵌入增强 |
| NoAttack | — | — | 无攻击基线 |

### 1.3 现有防御

| 防御 | 类型 | 实现位置 | 核心机制 |
|------|------|---------|---------|
| Krum / MultiKrum | 通用FL | `defense.py` | 梯度选择 |
| TrimmedMean / Median / Bulyan | 通用FL | `defense.py` | 鲁棒聚合 |
| NormBound | 通用FL | `server.py:normbound()` | 梯度范数裁剪 |
| Regula (C3D 客户端) | FedRec专用 | `client.py:FedRecClientDefense` | IMR+EDG |
| Ours (C3D 服务端) | FedRec专用 | `server.py:PopServer` | 频次归一化+噪声 |

### 1.4 核心数据结构与数据流

```
数据流:
  Server.items_emb (n_items × dim) ──→ Client.train_() ──→ items_emb_grad (n_target × dim)
  Server.linear_layers (MLP权重)   ──→ Client.train_() ──→ linear_layers_grad
              ↑                                                ↓
              └────────── Server.train_() 聚合 ──────────────┘
```

关键设计特点：
- **稀疏聚合**：每个客户端只更新其交互过的物品的 embedding 梯度
- **Client 类型**：正常客户端有 `_train_` 数据，恶意客户端无本地数据，直接构造伪梯度
- **Server 训练**：`PopServer.train_()` 对每个 batch 执行：收集梯度 → 防御处理 → 聚合更新

### 1.5 C3D 论文基线：已完成的第一个工作

**C3D 论文** (`elsarticle-template-num.tex`) 是已经完成的第一篇论文，投递 Neurocomputing 期刊，提出了**客户端-服务端协同防御框架**：

```
C3D框架:
  客户端: IMR (物品调制正则化) → 限制流行物品的embedding扰动幅度
        + EDG (嵌入方向引导) → 对齐用户偏好方向，KL散度约束跨轮次漂移
  服务端: 频次归一化 + 高斯噪声注入 → 轨迹一致性/稳定性信任评分 → 加权聚合
  验证: 3个数据集 × 5种攻击 × 7种基线防御, ER@10 降低约 97%
```

关键在于认识到 **C3D 的局限性直接催生了下一阶段的工作**，两者形成了清晰的继承关系：

#### 1.5.1 C3D 做了什么，没做什么

| 维度 | C3D 覆盖了 | C3D 没覆盖（下一阶段的切入空间） |
|------|-----------|-------------------------------|
| **检测空间** | embedding/梯度**数值空间** | 用户-物品交互**图拓扑空间** |
| **攻击谱系** | 5种针对性投毒 (2019-2024) | Spattack, PoisonFRS 等更高级攻击 (2024-2026) |
| **防御谱系** | 7种基线 + C3D自研 | ConDA, HiCS, UNION, rCL4FedRec (2023-2025) |
| **检测粒度** | 每轮独立信任评分 | 跨轮次的图结构轨迹建模 |
| **结构化建模** | 无显式图结构利用 | 子图异常 + 频谱分析 + 行为时序三视图 |

#### 1.5.2 从 C3D 到下一阶段的演进逻辑

```
C3D 论文（已完成）                          下一阶段（规划中）
────────────────────                    ────────────────────
一阶段防御（客户端+服务端）    ──→        三阶段防御（客户端+检测层+服务端）
                                                    ↑
数值空间检测                  ──→        数值空间 + 图拓扑空间 融合检测
                                                    ↑
攻击谱系: 5种                ──→        攻击谱系: 7-8种 (新增Spattack等)
                                                    ↑
防御谱系: 7种基线             ──→        防御谱系: 13种基线 (新增ConDA等)
                                                    ↑
论文贡献: 协同防御框架         ──→        论文贡献: 图拓扑检测 + 全面攻防对比
```

#### 1.5.3 第二篇论文的定位

**不是** "C3D的第二版"，而是 **结构互补的独立贡献**：

| | C3D (第一篇) | 第二阶段 (第二篇) |
|--|------------|-----------------|
| **核心贡献** | 客户端-服务端协同数值防御 | 多视图图拓扑异常检测框架 |
| **方法论** | IMR + EDG + 信任评分 | 子图特征 + 频谱分解 + 行为轨迹 + 多视图融合 |
| **检测维度** | 单维度（数值） | 三维度（图结构+频谱+行为） |
| **攻击覆盖** | 2019-2024 代表性攻击 | 扩展至 2024-2026 最新攻击 |
| **创新类型** | 方法创新（新防御框架） | 方法论创新（新检测范式） |
| **与C3D关系** | 独立工作 | 在C3D基础上扩展检测层，C3D作为基线之一 |

#### 1.5.4 论文中的衔接策略

**第二篇论文中提及 C3D 的方式**：

> **Abstract / Introduction**: "While existing defenses such as C3D [our prior work] achieve promising results in numerical feature space, they remain vulnerable to structurally disguised poisoning attacks that leave traces in the user-item interaction graph. In this paper, we propose a graph-aware anomaly detection layer that complements numerical-space defenses from a topological perspective."

> **Related Work**: "C3D [Neurocomputing 2025] is a client-cloud collaborative defense that combines IMR, EDG, and server-side trust scoring. However, its detection exclusively operates in the embedding/ gradient numerical space, lacking explicit graph structure modeling."

> **Proposed Method**: "We build upon C3D as the base defense framework (Section 3.1) and extend it with a multi-view graph anomaly detection module (Section 3.2-3.5). The detection layer operates orthogonally to C3D's numerical defense, providing complementary protection."

> **Experiments**: "We compare our proposed detection-enhanced framework against 13 defense baselines, including C3D [our prior work] and state-of-the-art methods ConDA [TKDD 2025], HiCS [SIGIR 2023], etc."

**关键原则**：C3D 不自引在 Related Work 里（会被审稿人认为凑引用），而是放在 **Proposed Method 的 Base Framework** 位置。这既自然展示了继承性，又不削弱第二篇的独立性。

---

## 二、代码可用性与复现策略

> 本项目的目标论文多数未公开源代码，这是 FedRec 安全研究领域的普遍现象。
> **核心策略**：优先级 = 论文贡献重要性 × 代码可用性 × 复现难度

### 复现可行性的三个层次

| 层次 | 说明 | 论文举例 |
|------|------|---------|
| **A级：论文描述充分** | 论文含完整算法伪代码/公式推导，可直接按描述实现 | Spattack (Algorithm 1-3), PoisonFRS, HiCS, UNION |
| **B级：有可参考代码** | 作者或第三方有开源代码，可直接参考/移植 | PoisonFedDLRS (GitHub), DARTS (4open), ProitMTA (GitHub) |
| **C级：高复杂度需简化** | 算法复杂且无代码，需实现简化版本 | ConDA (只做近似Shapley), DuAda (只做单阶段) |

### 学术正当性说明

论文中没有公开代码是**完全可接受的**。你可以在论文中这样表述：

> "We implement Spattack [AAAI 2025] based on the detailed algorithmic description in the original paper, adapted to our DL-FedRec framework with MLP-based prediction layers."

这并不减损贡献——**在你的框架上独立复现并验证已有攻击/防御**，本身就是在验证方法的跨框架泛化性，是有价值的学术工作。

---

## 三、任务一：引入最新攻击并复现整合

### 3.1 攻击选择与优先级

> 优先级评定综合考虑：**论文贡献重要性 × 代码可用性 × 复现难度**
> ✅ = 有公开代码可直接参考 / 🟡 = 无公开代码但论文描述充分 / ❌ = 无公开代码且实现复杂

| 优先级 | 攻击 | 会议 | 代码 | 核心思想 | 选入理由 |
|--------|------|------|------|---------|---------|
| **P0** | **Spattack (Byzantine)** | AAAI 2025 | 🟡 论文含详细 Algorithm 1-3 | 利用稀疏聚合脆弱性的拜占庭攻击，~50行可实现 | **最相关**，与你的 DL_FRS 稀疏聚合高度匹配，挑战现有防御 |
| **P0** | **PoisonFRS** | WWW 2024 | 🟡 核心逻辑极简单，~10行 | 零知识伪造用户攻击，仅需物品 embedding | 威胁模型真实，实验必需基线 |
| **P0** | **PoisonFedDLRS** | IJCAI 2022 | ✅ `github.com/rdz98/PoisonFedDLRS` | 随机近似+难用户挖掘 | 同一团队(浙大)有完整代码，直接参考 |
| **P1** | **HiCS (PSMU)** | SIGIR 2023 | 🟡 分层剪切概念简单，~100行 | 合成用户投毒+分层梯度剪切防御 | 经典攻击+防御搭档，一个文件搞定 |
| **P1** | **Spattack (Subgroup)** | WWW 2026 | ❌ 无公开代码 | 子群体针对性攻击，对比学习+聚类 | 最新研究方向，可在 Spattack 基础上扩展 |
| **P2** | **DuAda** | TOIS 2025 | ❌ 无公开代码，两阶段复杂 | 自适应分布攻击，虚拟用户模拟 | 最新针对性攻击，但复现周期长 |
| **P2** | **HMTA** | SIGIR 2024 | ❌ 无公开代码 | 多目标传输攻击 | 多目标场景，作为扩展实验 |

### 3.2 实施路径

#### 3.2.1 P0: Spattack (Byzantine) — AAAI 2025

**核心原理**：
- 利用 FedRec 稀疏聚合的脆弱性：每个物品的 embedding 仅由与之交互过的客户端更新
- 攻击者操纵自己更新的物品 embedding，破坏模型收敛
- 按攻击者知识分级：白盒、黑盒、零知识

**代码实施**：

新建 `Attack/Spattack/` 目录，包含：
- `Attack/Spattack/__init__.py`
- `Attack/Spattack/client.py` — Spattack 恶意客户端
- `Attack/Spattack/utils.py` — 辅助函数

**Spattack 恶意客户端类结构**：

```python
# Attack/Spattack/client.py
class SpattackByzantineClient(nn.Module):
    """
    Spattack 拜占庭攻击客户端
    利用稀疏聚合机制：在恶意客户端控制的物品上注入恶意梯度
    """
    def __init__(self, controlled_items, m_item, dim, epsilon=1.0, attack_mode='white'):
        """
        Args:
            controlled_items: 攻击者控制的物品列表
            m_item: 物品总数
            dim: embedding 维度
            epsilon: 扰动幅度
            attack_mode: 'white' (白盒, 有全局item emb), 'black' (黑盒), 'zero' (零知识)
        """
        self.controlled_items = controlled_items
        self.m_item = m_item
        self.dim = dim
        self.epsilon = epsilon
        self.mode = attack_mode

    def train_(self, items_emb, linear_layers, epoch):
        """
        生成恶意梯度：
        白盒: items_emb_grad = epsilon * sign(items_emb[controlled_items])
        黑盒: items_emb_grad = epsilon * random_noise
        零知识: 全零梯度（阻止更新）
        """
        ...
```

**main.py 集成**：

```python
# 在 main.py 中添加分支
elif args.attack == 'Spattack':
    from Attack.Spattack.client import SpattackByzantineClient
    # 分配受控物品：每个恶意客户端控制一个随机物品子集
    controlled_items_per_client = ...  # 从一部分交互数据中分配
    for items in controlled_items_per_client:
        clients.append(SpattackByzantineClient(
            items, m_item, args.dim, 
            epsilon=args.spattack_epsilon,
            attack_mode=args.spattack_mode
        ))
```

**parse.py 新增参数**：

```python
parser.add_argument('--spattack_epsilon', type=float, default=1.0, help='Spattack perturbation magnitude')
parser.add_argument('--spattack_mode', default='white', choices=['white', 'black', 'zero'], help='Spattack knowledge mode')
```

#### 2.2.2 P0: PoisonFRS — WWW 2024

**核心原理**：
- 零知识攻击：仅基于物品 embedding，无需任何用户数据、物品流行度、聚合规则
- 每个伪造用户上传一个精心构造的梯度，使目标物品的 embedding 被拉向一个随机方向
- 多个伪造用户的梯度累积后，目标物品获得高曝光率

**代码实施**：

在 `attack.py` 中添加 `PoisonFRSClient` 类：

```python
class PoisonFRSClient(nn.Module):
    """
    PoisonFRS - 零知识伪造用户投毒攻击 (WWW 2024)
    无需任何先验知识，仅通过上传精心构造的梯度
    """
    def __init__(self, target_items, m_item, dim):
        super().__init__()
        self._target_ = target_items
        self.m_item = m_item
        self.dim = dim

    def train_(self, items_emb, linear_layers, epoch):
        """
        构造伪梯度：
        - epsilon * unit_vector 方向指向目标物品
        - 或者 epsilon * random_vector
        """
        target_emb = items_emb[self._target_].clone().detach()
        # 梯度方向：与当前 target embedding 方向相反（拉向原点）
        grad = -args.poisonfrs_epsilon * F.normalize(target_emb, dim=-1)
        items_emb_grad = grad  # shape: [len(target), dim]
        linear_layers_grad = None
        return self._target_, items_emb_grad, linear_layers_grad, None
```

#### 2.2.3 P1: DuAda — TOIS 2025

**核心原理**：
- 两阶段：虚拟用户模拟（逆优化生成真实用户特征）+ 自适应分布攻击（多原型聚类）
- 攻击梯度更隐蔽，能自适应绕避防御

**实施策略**：
在 `attack.py` 中添加 `DuAdaAttackClient`，实现简化的两阶段攻击：
1. **阶段一**：利用公开交互数据估计用户 embedding 分布
2. **阶段二**：生成与正常用户分布相近的恶意梯度

#### 2.2.4 P1: Spattack (Subgroup) — WWW 2026

**核心原理**：
- 针对特定用户子群体的攻击
- 使用对比学习分离子群体 embedding + 聚类增强相关物品集 + 嵌入对齐

**实施策略**：
在 `Attack/Spattack/` 中添加子群体攻击变体，核心是构建子群体 target 映射。

### 3.3 攻击整合文件结构

```
DL_FRS/
├── attack.py                    # 原有攻击 + PoisonFRS + DuAda
├── Attack/
│   ├── FedRecAttack/            # 原有
│   ├── Spattack/                # 新增
│   │   ├── __init__.py
│   │   ├── client.py            # Spattack Byzantine + Subgroup
│   │   └── utils.py
│   └── base.py                  # 新增：攻击基类，统一接口
```

### 3.4 创新点

1. **攻击覆盖面扩展**：从 5 种针对性攻击扩展到覆盖拜占庭攻击、零知识攻击、子群体攻击，形成完整的攻击谱系
2. **第一次在统一框架下对比新旧攻击**：揭示"旧防御为何无法防御新攻击"的演化路径
3. **实验贡献**：为社区提供标准化的攻击复现基准

---

## 四、任务二：引入最新防御并复现整合

### 4.1 防御选择与优先级

> 优先级评定综合考虑：**论文贡献重要性 × 代码可用性 × 复现难度**

| 优先级 | 防御 | 会议 | 代码 | 核心思想 | 选入理由 |
|--------|------|------|------|---------|---------|
| **P0** | **HiCS** | SIGIR 2023 | 🟡 分层梯度剪切，~100行 | 分层梯度剪切 + 稀疏化更新 | 经典 FedRec 防御，概念简单，与攻击 PSMU 同论文 |
| **P0** | **UNION** | AAAI 2023 | 🟡 对比学习正则化，清晰 | 对比学习正则化 + 均匀性过滤 | 早期 FedRec 专用防御，与 ClusterAttack 同论文 |
| **P1** | **rCL4FedRec** | Sci China 2025 | 🟡 论文公式完整 | 对比学习 + 流行度正则化 | 对比学习防御最新代表，公式清晰可复现 |
| **P1** | **ConDA (简化版)** | TKDD 2025 | ❌ 无公开代码，实现简化 | 贡献感知贝叶斯知识蒸馏聚合 | FedRec 专用防御，但只实现近似 Shapley 版本 |
| **P2** | **SPMC** | ICML 2025 | ❌ 通用FL，迁移需适配 | 边际协作 + 自净化 | 可迁移至 FedRec，但适配工作量大 |

### 4.2 实施路径

#### 4.2.1 P0: HiCS — SIGIR 2023

**核心原理**：
- **分层梯度剪切**：按物品流行度/梯度范数分层，对每层独立剪切梯度幅度
- **稀疏化更新**：只保留 Top-K 最重要梯度参数，减少恶意梯度的影响范围
- **带噪声的裁剪阈值**：防止攻击者通过反向推导阈值来绕过

**代码实施**：

在 `server.py` 中添加 `hics_gradient_clip` 函数：

```python
# server.py

def hics_gradient_clip(items_emb_grad, items_indices, items_popularity, clip_threshold=5.0):
    """
    HiCS 分层梯度剪切 (SIGIR 2023)
    按物品流行度分层，对每层独立剪切梯度
    """
    # 按流行度分层（高频/中频/低频）
    pop_bins = np.percentile(items_popularity, [33, 67])
    layers = {'high': [], 'mid': [], 'low': []}
    
    for i, item in enumerate(items_indices):
        pop = items_popularity[item]
        if pop >= pop_bins[1]:
            layers['high'].append(i)
        elif pop >= pop_bins[0]:
            layers['mid'].append(i)
        else:
            layers['low'].append(i)
    
    # 对每层独立剪切，加入噪声防止阈值探测
    for layer_name, indices in layers.items():
        if not indices:
            continue
        layer_grad = items_emb_grad[indices]
        norm = layer_grad.norm(p=2, dim=-1, keepdim=True)
        threshold = clip_threshold * (1 + 0.01 * torch.randn(1))  # 带噪声阈值
        scale = threshold / (norm + 1e-8)
        scale = torch.where(scale < 1, scale, torch.ones_like(scale))
        items_emb_grad[indices] = layer_grad * scale
    
    # 稀疏化：只保留 Top-K 最大幅度的梯度
    k = int(items_emb_grad.shape[0] * 0.5)  # 保留 50%
    top_k_indices = items_emb_grad.norm(dim=-1).topk(k).indices
    mask = torch.zeros_like(items_emb_grad)
    mask[top_k_indices] = 1
    items_emb_grad = items_emb_grad * mask
    
    return items_emb_grad
```

**集成方式**：
- 在 `PopServer.train_()` 中，当 `args.defense == 'HiCS'` 时，对每个客户端的梯度调用此函数
- 可直接替代原有的 NormBound 逻辑

#### 4.2.2 P0: UNION — AAAI 2023

**核心原理**：
- **对比学习正则化**：让物品 embedding 趋向均匀分布（在超球面上均匀散布）
- **均匀性过滤**：更新后检查每个客户端上传的物品 embedding 的均匀性得分，得分异常（局部聚集）的视为恶意
- 与 ClusterAttack（让 embedding 聚簇以破坏推荐排序）形成攻防对偶

**代码实施**：

在 `server.py` 或 `defense.py` 中添加 `UNION` 过滤函数：

```python
# server.py

def union_uniformity_score(updated_emb_grad, items_emb, eps=1e-8):
    """
    UNION 均匀性检测 (AAAI 2023)
    通过对比学习正则化衡量更新分布的均匀性
    正常梯度维持均匀分布，恶意梯度导致局部聚簇
    """
    # 计算当前 embedding 的成对余弦相似度
    emb = items_emb + updated_emb_grad  # 模拟更新后的 embedding
    emb_norm = F.normalize(emb, dim=-1)
    similarity = emb_norm @ emb_norm.T  # [n, n]
    
    # 均匀性 = log(平均成对距离)
    mask = ~torch.eye(similarity.shape[0], dtype=torch.bool)
    avg_sim = similarity[mask].mean()
    uniformity = -torch.log(avg_sim + eps)  # 越低越均匀
    
    return uniformity.item()

def union_filter(client_updates, items_emb, threshold=0.8):
    """
    UNION 过滤：剔除均匀性得分异常（局部聚簇）的客户端
    """
    scores = []
    for update in client_updates:
        score = union_uniformity_score(update, items_emb)
        scores.append(score)
    
    scores = torch.tensor(scores)
    # 均匀性明显低于中位数 → 异常
    median = scores.median()
    mad = (scores - median).abs().median()  # 中位数绝对偏差
    anomaly_mask = (scores < median - 2 * mad) | (scores > median + 2 * mad)
    
    return anomaly_mask

#### 4.2.3 P1: ConDA (简化版) — TKDD 2025

**核心原理**：
- **近似 Shapley 值贡献估计**：使用蒙特卡洛采样近似每个客户端的边际贡献（Shapley值），而非精确计算
- **贝叶斯知识蒸馏聚合**：贡献大的客户端权重高，异常客户端被自然抑制
- **简化策略**：用损失变化率替代完整 Shapley 值计算，将复杂度从 O(N!) 降到 O(N·M)

**代码实施**：

在 `server.py` 中添加简化版 ConDA 聚合：

```python
# server.py

def conda_approximate_contribution(clients_items_emb_grad, baseline_grad, num_samples=50):
    """
    ConDA 近似贡献估计 (简化版, TKDD 2025)
    使用损失下降量代替精确 Shapley 值
    """
    n = len(clients_items_emb_grad)
    contributions = []
    
    for i in range(n):
        # 蒙特卡洛采样：随机打乱客户端顺序
        # 近似边际贡献 = 加入该客户端前后聚合梯度的差异
        marginal_contribs = []
        for _ in range(num_samples):
            perm = np.random.permutation([j for j in range(n) if j != i])
            # 逐步累积
            agg_before = baseline_grad.clone()
            for idx in perm[:max(1, len(perm)//2)]:
                agg_before += clients_items_emb_grad[idx]
            agg_after = agg_before + clients_items_emb_grad[i]
            # 边际贡献 = 加入后的差异
            marginal = (agg_after - agg_before).norm(p=2).item()
            marginal_contribs.append(marginal)
        
        contributions.append(np.mean(marginal_contribs))
    
    return contributions

def conda_aggregate(clients_items_emb_grad, contributions, temperature=1.0):
    """
    ConDA 知识蒸馏聚合
    贡献大→权重高，贡献小→被抑制
    """
    weights = F.softmax(torch.tensor(contributions) / temperature, dim=0)
    aggregated = sum(w * g for w, g in zip(weights, clients_items_emb_grad))
    return aggregated, weights
```

**parse.py 新增参数**：

```python
parser.add_argument('--conda_mc_samples', type=int, default=50, help='Monte Carlo samples for Shapley')
parser.add_argument('--conda_temperature', type=float, default=1.0, help='Knowledge distillation temperature')
```

### 4.3 防御整合框架

为了统一管理多种防御策略，建议重构 server.py 的防御调度。

**建议架构**：

```
server.py PopServer 重构：
  train_() 流程：
    1. 客户端训练 → 收集梯度
    2. 防御策略选择器 → 根据 args.defense 路由到不同聚合逻辑
    3. 模型更新

Defense Router:
  ├── 'NoDefense'    → 直接平均聚合
  ├── 'Krum'/'Median' 等 → defense.py 中的通用FL防御
  ├── 'Regula'       → FedRecClientDefense 客户端防御
  ├── 'Ours'         → C3D 服务端防御（频次归一化+噪声）
  ├── 'ConDA'        → 贝叶斯知识蒸馏聚合（新增）
  ├── 'HiCS'         → 分层梯度剪切（新增）
  ├── 'UNION'        → 对比学习正则化过滤（新增）
  └── 'rCL4FedRec'   → 对比学习+流行度正则化（新增）
```

### 4.4 创新点

1. **防御谱系扩展**：从 8 种防御扩展到 13+ 种，形成覆盖主干FL、FedRec专用、图结构检测的完整防御基线库
2. **HiCS 从通用FL迁移至深度 FedRec 框架**：在 MF 框架上验证的 HiCS 首次扩展至 MLP 架构
3. **新旧防御对比分析**：揭示 2023→2025 年防御方法的演进趋势——从数值空间到结构化空间

---

## 五、任务三：基于子图异常的投毒行为检测与刻画（检测层）

### 5.1 核心思路

**关键洞察**：现有防御（包括 C3D 的 IMR+EDG）都在 **embedding/梯度数值空间** 检测异常，攻击者可以通过精心构造的梯度伪装绕过。而 **投毒攻击在用户-物品交互二部图的拓扑结构上留下的痕迹** 是难以伪装的。

**技术路线**：将 FedRec 的用户-物品交互显式建模为二部图，从三个互补视图检测异常：

```
视图一：图结构视图  ── 用户局部交互子图的拓扑异常
视图二：频谱视图    ── 图拉普拉斯谱空间的异常偏移
视图三：行为时序视图 ── 更新模式跨轮次的异常突变
          ↓
  多视图融合 → 异常检测分数 → 防御策略的输入
```

### 5.2 模块设计

新建 `detection/` 目录，包含：

```
detection/
├── __init__.py
├── base.py                   # 检测器基类
├── subgraph_detector.py      # 方向A：子图结构异常检测
├── spectral_detector.py      # 方向B：频谱异常检测
├── behavioral_detector.py    # 方向C：行为时序异常检测
├── fusion.py                 # 多视图融合
└── graph_utils.py            # 二部图构建工具函数
```

### 5.3 方向A：子图结构异常检测（SubgraphDetector）

#### 5.3.1 原理

每个用户的交互历史构成用户-物品二部图上的一个 **局部子图**。正常用户的局部子图遵循自然的长尾分布和同质性模式；伪造用户/受控用户的子图会表现出结构性异常。

#### 5.3.2 具体实施

**步骤一：构建用户交互二部图**

```python
# detection/graph_utils.py

class UserItemBipartiteGraph:
    """
    用户-物品交互二部图
    基于 FedRecServer.items_emb 的更新模式构建
    """
    def __init__(self, all_train_ind, m_item):
        self.num_users = len(all_train_ind)
        self.num_items = m_item
        # 邻接矩阵: users × items
        self.adj = np.zeros((self.num_users, self.num_items))
        for u_id, items in enumerate(all_train_ind):
            self.adj[u_id, items] = 1
    
    def get_user_subgraph(self, user_id):
        """提取用户子图的邻接关系"""
        interacted_items = np.where(self.adj[user_id] == 1)[0]
        # 返回用户交互的物品集合
        return interacted_items
```

**步骤二：提取子图结构特征**

```python
# detection/subgraph_detector.py

class SubgraphFeatureExtractor:
    """
    子图结构特征提取器
    为每个客户端提取局部子图的拓扑特征
    """
    def extract_features(self, user_id, train_items, all_train_ind, items_popularity):
        """
        提取特征向量：
        - degree_distribution: 交互物品的度分布（偏度、峰度）
        - motif_counts: 子图 motif 计数
        - popularity_distribution: 交互物品的流行度分布
        - clustering_coefficient: 局部聚类系数（用户交互物品之间的共现性）
        - homogeneity: 同质性系数
        """
        features = {}
        
        # 1. 度分布特征
        item_degrees = items_popularity[train_items]
        features['degree_mean'] = np.mean(item_degrees)
        features['degree_std'] = np.std(item_degrees)
        features['degree_skew'] = skew(item_degrees) if len(item_degrees) > 1 else 0
        features['degree_kurtosis'] = kurtosis(item_degrees) if len(item_degrees) > 1 else 0
        
        # 2. 流行度分布特征
        pop_rank = np.argsort(items_popularity)[::-1]  # 从高到低
        top_k_items = set(pop_rank[:int(len(pop_rank)*0.1)])  # Top 10% 流行
        popular_ratio = sum(1 for item in train_items if item in top_k_items) / len(train_items)
        features['popular_ratio'] = popular_ratio
        
        # 3. 共现性特征（交互物品之间被同一用户交互的频率）
        # 物品-物品共现矩阵的子集
        co_occurrence = self._compute_co_occurrence(train_items, all_train_ind)
        features['co_occurrence_mean'] = np.mean(co_occurrence) if len(co_occurrence) > 0 else 0
        features['co_occurrence_std'] = np.std(co_occurrence) if len(co_occurrence) > 0 else 0
        
        # 4. 交互数量（子图大小）
        features['n_interactions'] = len(train_items)
        
        return features
    
    def _compute_co_occurrence(self, items, all_train_ind):
        """计算一组物品之间的共现次数"""
        item_set = set(items)
        co_occur = []
        for user_items in all_train_ind:
            overlap = item_set & set(user_items)
            if len(overlap) >= 2:
                co_occur.append(len(overlap) - 1)
        return np.array(co_occur)
```

**步骤三：One-Class 异常检测**

```python
# detection/subgraph_detector.py

from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

class SubgraphAnomalyDetector:
    """
    基于子图特征的 one-class 异常检测器
    在训练初期收集正常客户端的特征分布，建立"正常行为指纹库"
    """
    def __init__(self, contamination=0.1):
        self.detector = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=100
        )
        self.is_fitted = False
    
    def fit(self, normal_features):
        """用正常客户端的特征训练"""
        self.detector.fit(normal_features)
        self.is_fitted = True
    
    def predict(self, features):
        """返回异常分数（越低越异常）"""
        if not self.is_fitted:
            return np.zeros(len(features))
        return self.detector.score_samples(features)
```

### 5.4 方向B：频谱异常检测（SpectralDetector）

#### 5.4.1 原理

投毒攻击（尤其是批量伪造用户注入）会显著改变用户-物品交互图的 **谱空间结构**，在拉普拉斯矩阵的特征值分布上产生异常偏移。

#### 5.4.2 具体实施

```python
# detection/spectral_detector.py

import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

class SpectralAnomalyDetector:
    """
    基于图频谱的异常检测器
    分析用户-物品交互图拉普拉斯矩阵的谱特征
    """
    def __init__(self, n_eigenvalues=20):
        self.n_eigenvalues = n_eigenvalues
        self.normal_spectral_profile = None  # 正常谱分布
        self.normal_spectral_gap = None      # 正常谱隙
    
    def build_laplacian(self, adj_matrix):
        """构建归一化拉普拉斯矩阵 L = I - D^{-1/2} A D^{-1/2}"""
        # adj_matrix: sparse matrix [n_users + n_items, n_users + n_items]
        row_sum = np.array(adj_matrix.sum(axis=1)).flatten()
        d_inv_sqrt = sp.diags(1.0 / np.sqrt(row_sum + 1e-10))
        L = sp.eye(adj_matrix.shape[0]) - d_inv_sqrt @ adj_matrix @ d_inv_sqrt
        return L
    
    def extract_spectral_features(self, adj_matrix):
        """
        提取频谱特征：
        - 前k个特征值分布
        - 谱隙 (spectral gap)
        - 谱能量分布
        """
        L = self.build_laplacian(adj_matrix)
        # 计算最小的 k+1 个特征值
        eigenvalues = eigsh(L, k=min(self.n_eigenvalues + 1, L.shape[0] - 2), 
                           which='SM', return_eigenvectors=False)
        
        features = {}
        features['eigenvalues'] = eigenvalues[:self.n_eigenvalues]
        features['spectral_gap'] = eigenvalues[1] - eigenvalues[0] if len(eigenvalues) > 1 else 0
        features['spectral_energy'] = np.sum(eigenvalues ** 2)
        features['eigenvalue_entropy'] = -np.sum(eigenvalues * np.log(eigenvalues + 1e-10))
        
        return features
    
    def detect_anomaly(self, current_spectral_features):
        """
        基于频谱特征的异常检测
        与正常谱分布比较，计算偏离程度
        """
        if self.normal_spectral_profile is None:
            return 0.0
        
        # 计算马氏距离或欧氏距离
        gap_deviation = abs(current_spectral_features['spectral_gap'] - 
                          self.normal_spectral_profile['spectral_gap'])
        energy_deviation = abs(current_spectral_features['spectral_energy'] - 
                             self.normal_spectral_profile['spectral_energy'])
        
        anomaly_score = (gap_deviation + energy_deviation) / 2.0
        return anomaly_score
```

### 5.5 方向C：行为时序异常检测（BehavioralDetector）

#### 5.5.1 原理

跨轮次追踪客户端的更新模式。正常客户的更新模式是稳定演化的，而攻击者客户端因没有真实本地数据，其跨轮次更新模式会出现跳跃式变化。

#### 5.5.2 具体实施

```python
# detection/behavioral_detector.py

class BehavioralAnomalyDetector:
    """
    基于跨轮次行为时序的异常检测器
    追踪每个客户端在各epoch的：
    - 梯度范数变化轨迹
    - 更新方向一致性（沿用C3D的EDG思想）
    - 交互物品集合的变化
    """
    def __init__(self, num_clients, window_size=5):
        self.window_size = window_size
        # 存储每个客户端的历史记录
        self.history = {
            'grad_norms': [[] for _ in range(num_clients)],
            'update_directions': [[] for _ in range(num_clients)],
            'item_sets': [set() for _ in range(num_clients)],
        }
    
    def update(self, client_id, grad_norm, update_direction, items):
        """更新客户端历史"""
        self.history['grad_norms'][client_id].append(grad_norm)
        self.history['update_directions'][client_id].append(update_direction)
        self.history['item_sets'][client_id].update(items)
    
    def extract_behavioral_features(self, client_id):
        """
        提取行为特征：
        - grad_norm_std: 梯度范数的跨轮次标准差（攻击者跳跃大）
        - grad_norm_trend: 梯度范数变化趋势（slope）
        - direction_stability: 更新方向余弦相似度的均值（攻击者方向多变）
        - item_set_growth: 交互物品集合的增长率（攻击者集合固定）
        """
        features = {}
        norms = self.history['grad_norms'][client_id]
        directions = self.history['update_directions'][client_id]
        
        if len(norms) >= 2:
            features['norm_std'] = np.std(norms)
            features['norm_trend'] = (norms[-1] - norms[0]) / len(norms)
        else:
            features['norm_std'] = 0
            features['norm_trend'] = 0
        
        if len(directions) >= 2:
            similarities = [cosine_similarity(directions[i], directions[i+1]) 
                          for i in range(len(directions)-1)]
            features['direction_stability'] = np.mean(similarities)
        else:
            features['direction_stability'] = 1.0
        
        features['item_set_size'] = len(self.history['item_sets'][client_id])
        
        return features
```

### 5.6 多视图融合（MultiViewFusion）

```python
# detection/fusion.py

class MultiViewAnomalyFusion:
    """
    多视图异常分数融合
    将子图结构、频谱、行为三个视图的异常分数融合为综合检测分数
    """
    def __init__(self, weights=None):
        # 可学习权重或固定权重
        self.weights = weights if weights else {
            'subgraph': 0.4,
            'spectral': 0.3,
            'behavioral': 0.3
        }
    
    def fuse(self, subgraph_score, spectral_score, behavioral_score):
        """
        加权融合 → 综合异常分数
        额外计算"一致性惩罚"：三个视图的分数差异越大，惩罚越大
        """
        scores = np.array([subgraph_score, spectral_score, behavioral_score])
        weights = np.array([self.weights['subgraph'], 
                           self.weights['spectral'], 
                           self.weights['behavioral']])
        
        # 加权和
        weighted_sum = np.dot(weights, scores)
        
        # 一致性惩罚: 三个视图的方差
        consistency_penalty = np.var(scores) * 0.1
        
        # 最终分数
        final_score = weighted_sum - consistency_penalty
        
        return {
            'final_score': final_score,
            'subgraph_score': subgraph_score,
            'spectral_score': spectral_score,
            'behavioral_score': behavioral_score,
            'consistency': 1.0 - consistency_penalty,
            'decision': 'anomaly' if final_score > 0.5 else 'normal'
        }
```

### 5.7 与 Server 的集成

**核心集成点**：在 `PopServer.train_()` 中嵌入检测模块

```python
# server.py 中的修改

class PopServer(nn.Module):
    def __init__(self, m_item, dim, layers):
        super().__init__()
        # ... 原有初始化 ...
        
        # 新增：检测模块
        if args.enable_detection:
            self.detector = DetectionPipeline(
                num_clients=0,  # 运行时设置
                m_item=m_item,
                all_train_ind=None
            )
            # 结果存储
            self.detection_results = {}  # client_id → anomaly score
    
    def train_(self, clients, batch_clients_idx, epoch, mal_start_ind):
        # ... 原有训练逻辑 ...
        
        # 新增：对每个客户端收集检测数据
        if args.enable_detection:
            for idx, user in enumerate(batch_clients_idx):
                client = clients[user]
                # 收集梯度信息用于检测
                grad_norm = items_emb_grad.norm(p=2).item()
                items = ...  # 当前 batch 中的物品
                self.detector.update(user, grad_norm, items_emb_grad, items)
            
            # 每轮检测并输出结果
            if epoch % args.detection_interval == 0:
                self.detection_results = self.detector.detect_all()
```

### 5.8 检测层的 parse.py 参数

```python
# parse.py 新增参数

# 检测模块
parser.add_argument('--enable_detection', action='store_true', help='Enable subgraph anomaly detection')
parser.add_argument('--detection_interval', type=int, default=5, help='Detection evaluation interval (epochs)')
parser.add_argument('--detection_contamination', type=float, default=0.1, help='Expected anomaly ratio')

# 子图检测
parser.add_argument('--subgraph_weight', type=float, default=0.4, help='Subgraph view weight in fusion')
parser.add_argument('--n_eigenvalues', type=int, default=20, help='Number of eigenvalues for spectral detection')

# 行为检测
parser.add_argument('--behavior_window', type=int, default=5, help='Behavioral history window size')

# 检测后处理
parser.add_argument('--detection_threshold', type=float, default=0.5, help='Anomaly threshold for binary decision')
```

### 5.9 创新点

| 创新维度 | 具体贡献 | 相比现有工作的提升 |
|---------|---------|------------------|
| **检测视角** | 从纯数值空间 → 图拓扑空间 | 攻击者更难伪装拓扑异常 |
| **多视图融合** | 图结构+频谱+行为三视图 | 单视图易绕过，三视图伪装难度指数级上升 |
| **可解释性** | 输出每个视图的异常分数和"指纹" | 不仅检测是否异常，还给出"为什么异常" |
| **检测-防御闭环** | 检测结果直接指导防御策略 | 实现差异化防御（高风险剔除、中风险降权、低风险正常） |
| **领域交叉** | 图异常检测 × 联邦推荐安全 | 首次将子图异常检测系统性地引入 FedRec 投毒防御 |

### 5.10 论文贡献的章节映射

| 检测模块 | 对应论文章节 | 核心论点 |
|---------|-------------|---------|
| 子图结构检测 | Ch.3.1 "用户交互子图的结构性异常模式" | 正常子图 vs 攻击子图的拓扑差异 |
| 频谱检测 | Ch.3.2 "图频谱域的异常信号检测" | 谱空间攻击痕迹的理论可解释性 |
| 行为时序检测 | Ch.3.3 "跨轮次更新模式异常" | 攻击者无法模拟自然演化轨迹 |
| 多视图融合 | Ch.3.4 "多视图行为一致性检测与融合" | 三视图一致性地攻击伪装难度证明 |
| 融合分数→防御 | Ch.4.1 "检测驱动的自适应聚合" | 差异化防御策略设计 |

---

## 六、三个任务的依赖关系与实施顺序

```
任务一：引入攻击 ─────────→ 任务二：引入防御
     │                            │
     │                            │
     └──────── 提供检测对象 ──────→ 任务三：检测层
                                     │
                                     │ 提供输入
                                     ↓
                                 任务二：防御层
                                 (检测指导防御)
```

### 6.1 推荐实施时序

```
第1周：任务一（攻击引入 - P0快速实现）
  ├── Spattack Byzantine（论文Algorithm 1-3参考，~50行代码）
  ├── PoisonFRS（~10行核心逻辑）
  └── PoisonFedDLRS（有公开代码可直接参考）

第2-4周：任务三（检测层）- 最核心创新
  ├── 二部图构建 + 子图特征提取
  ├── 频谱分析模块
  ├── 行为时序追踪模块
  └── 多视图融合 + 异常检测评估（AUC, F1）

第5-6周：任务一（补充攻击）+ 任务二（防御引入）
  ├── HiCS 实现（与攻击 PSMU 同论文，分层剪切 ~100行）
  ├── UNION 实现（对比学习正则化）
  ├── rCL4FedRec 实现（论文公式完整）
  └── ConDA 简化版（近似 Shapley）

第7-8周：全面实验
  ├── 攻击 vs 防御的全面对比（7攻击 × 13防御 × 3数据集）
  ├── 检测模块消融实验（方向A/B/C独立性分析）
  └── 检测-防御闭环效果验证
```

### 6.2 文件修改追踪

| 文件 | 任务一 | 任务二 | 任务三 |
|------|-------|-------|-------|
| `attack.py` | +PoisonFRS, DuAda | — | — |
| `Attack/Spattack/` (新建) | +Spattack | — | — |
| `defense.py` | — | +UNION, HiCS | — |
| `server.py` | — | +ConDA, 重构防御路由 | +检测模块集成 |
| `detection/` (新建) | — | — | +全部检测模块 |
| `client.py` | — | — | +检测数据收集接口 |
| `main.py` | +攻击路由 | +防御路由 | +检测流程 |
| `parse.py` | +攻击参数 | +防御参数 | +检测参数 |
| `eval.py` | +检测评估指标 | — | — |

---

## 七、论文写作要点

### 7.1 三个任务对应的贡献点

| 任务 | 贡献点 | 论文中的表达 |
|------|-------|-------------|
| **C3D基线集成** | 将 C3D 作为 Base Framework 融入 Proposed Method | "We build upon our prior work C3D as the base defense framework (Section 3.1), which operates in the numerical embedding space. We now extend it with a graph-aware detection layer." |
| **任务一** | 扩展攻击谱系，统一对比框架 | "我们首次在统一的 DL-FedRec 框架下复现并对比了 2023-2026 年的 8 种代表性投毒攻击，包括从针对性攻击到拜占庭攻击再到子群体攻击的演化谱系" |
| **任务二** | 建立全面的防御基线库 | "我们将防御基线从 C3D 涵盖的 7 种扩展到包括 ConDA、HiCS 在内的 13 种方法，覆盖了从数值鲁棒聚合到结构化知识蒸馏的防御谱系" |
| **任务三（核心）** | 提出基于子图异常的多视图检测框架 | "我们提出了 FedRec 中首个基于图拓扑结构的投毒行为检测框架，从子图结构、频谱分布、行为时序三个互补视图检测异常，实现攻击检测的 AUC ≥ 0.85" |

### 7.2 论文结构建议

```
Title: "From Embedding Space to Graph Topology: 
        A Multi-View Anomaly Detection Framework for 
        Federated Recommendation Security"

Abstract:
  - 问题：FedRec 投毒攻击日益复杂，现有防御（包括我们之前的工作 C3D）
    局限于 embedding/梯度数值空间，缺乏对用户-物品交互图拓扑结构的建模
  - 方案：提出多视图图异常检测框架，在 C3D 数值防御之上叠加图拓扑检测层
  - 结果：全面实验验证（8攻击 × 13防御 × 3数据集），检测AUC ≥ 0.85

1. Introduction
  - FedRec 安全问题背景
  - 现有工作局限（数值空间、单视图、被动防御）
  - 从 C3D 到图拓扑检测的演进动机
  - 本文贡献的三个层次

2. Related Work
  2.1 FedRec 投毒攻击（含 C3D 已覆盖的 + 新引入的 Spattack, PoisonFRS 等）
  2.2 FedRec 防御方法（含 C3D 作为代表性防御之一 + ConDA, HiCS 等）
  2.3 图异常检测方法（CARE, CVGAD, RHO 等）

3. Proposed Method
  3.1 Base Framework: C3D Client-Cloud Defense (our prior work)
      - IMR 物品调制正则化
      - EDG 嵌入方向引导
      - 服务端信任评分与加权聚合
  3.2 多视图图异常检测层（本文核心贡献）
      - 子图结构异常检测
      - 图频谱异常检测
      - 跨轮次行为异常检测
      - 多视图融合与异常判定
  3.3 Detection-Guided Robust Aggregation
      - 检测驱动的自适应聚合
      - 差异化防御策略

4. Experiments
  4.1 设置（攻击/防御配置、数据集、评估指标）
  4.2 检测性能评估（AUC, F1, TPR, FAR）
  4.3 端到端防御效果（ER@K, HR@K, NDCG@K）
      - 含与 C3D (baseline) 的直接对比
  4.4 消融研究（各视图贡献、检测阈值）
  4.5 参数敏感性分析

5. Theoretical Analysis
  - 攻击-防御空间博弈分析
  - 泛化误差上界

6. Conclusion
```

### 7.3 关键图表清单

| 图表 | 内容 | 数据来源 |
|------|------|---------|
| 图1 | 多视图检测框架总览图 | 架构设计 |
| 图2 | 正常用户 vs 攻击用户的子图结构对比示例 | 方向A实验结果 |
| 图3 | 正常图 vs 受攻击图的频谱密度对比 | 方向B实验结果 |
| 图4 | 检测-防御闭环架构图 | 整体框架 |
| 表1 | 攻击汇总表（8种） | 任务一 |
| 表2 | 防御汇总表（13种） | 任务二 |
| 表3 | 检测性能对比（AUC/F1） | 任务三 |
| 表4 | 端到端防御效果（ER@10/HR@10/NDCG@10） | 全部实验 |
| 表5 | 消融研究 | 方向A/B/C独立性 |

---

## 八、风险与缓解

| 风险 | 影响 | 缓解方案 |
|------|------|---------|
| C3D 检测层集成冲突 | 检测层的异常评分可能与 C3D 的信任评分冲突 | 将检测层作为 C3D 信任评分的**前处理**：检测层输出异常分数 → 调整 C3D 信任评分权重 → 加权聚合 |
| 子图特征提取计算开销大 | 训练速度变慢 | 异步特征提取，每 N 轮计算一次 |
| 频谱分解在大量物品下不可行 | 无法计算 | 使用随机矩阵理论近似，或采样子图 |
| 检测模块在早期 epoch 无足够历史 | 冷启动问题 | 使用初始几轮的统计数据建立基线 |
| ConDA 的 Shapley 值计算复杂 | 训练时间增加 | 使用蒙特卡洛近似，限制采样次数 |
| 新攻击与新防御的集成调试 | 实验周期延长 | 逐个集成验证，确保每个攻击/防御可独立运行 |
