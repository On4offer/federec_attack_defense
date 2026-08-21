# Popular Items N 参数问题修复报告

## 问题描述

在运行 `popular_items_N` 实验时，发现更换不同的 N 值（5, 10, 50, 250）跑出来的结果完全相同，每个 epoch 的结果都相同。

## 问题分析

经过代码审查，发现了以下问题：

### 1. PIECKUEA 攻击方法的问题

**位置**: `DL_FRS/attack.py` 第 101-115 行

**问题**: 
- `args.size` 参数只在 `epoch==1` 和 `epoch==2` 时被使用来选择 popular items
- 在 `epoch > 2` 时，`self.rank` 不再更新，导致后续所有 epoch 都使用相同的 popular items 集合
- 这意味着即使改变 `args.size` 参数，也只会在 epoch 1 和 2 时产生影响，之后 `self.rank` 就固定了

**原始代码**:
```python
if epoch==1:
    # ... 计算 self.rank
if epoch==2:
    # ... 更新 self.rank
# epoch > 2 时，self.rank 不再更新
```

### 2. PIECKIPE 攻击方法的问题

**位置**: `DL_FRS/attack.py` 第 167-185 行

**问题**: 
- 与 PIECKUEA 相同，`args.size` 只在 `epoch==1` 和 `epoch==2` 时被使用
- `self.rank` 和 `self.weighted` 在 epoch > 2 时不再更新

### 3. A-hum 和 A-ra 攻击方法

**位置**: `DL_FRS/attack.py` 第 52 行

**问题**: 
- 硬编码了 `s = 10`，完全没有使用 `args.size` 参数
- 这些攻击方法不使用 popular items，所以 `args.size` 不应该影响它们（这是设计上的，不是 bug）

### 4. PipAttackEB 攻击方法

**位置**: `DL_FRS/attack.py` 第 210-254 行

**问题**: 
- 完全不使用 `args.size` 参数
- 这个攻击方法不使用 popular items，所以 `args.size` 不应该影响它（这是设计上的，不是 bug）

## 修复方案

### 修复 1: PIECKUEA - 在每个 epoch 更新 popular items

**修改**: 在 `epoch > 2` 时，继续更新 `self.rank`，使其能够反映当前的 embedding 变化

**修复后的代码**:
```python
if epoch==1:
    # ... 初始化
elif epoch==2:
    # ... 第一次更新
elif epoch > 2:
    # 在 epoch > 2 时，继续更新 popular items 的选择（基于 embedding 变化）
    if self.old_items_emb is not None:
        delta_norm = (new_items_emb-self.old_items_emb).norm(2, dim=-1, keepdim=True)
        delta_norm[self._target_] = - (1 << 10)
        _, self.rank = torch.topk(-delta_norm, args.size, dim=0)
        self.old_items_emb = new_items_emb.clone().detach()

# 确保 self.rank 已初始化
if self.rank is None:
    # 如果 rank 未初始化，使用 epoch 1 的逻辑
    ...
```

### 修复 2: PIECKIPE - 在每个 epoch 更新 popular items

**修改**: 与 PIECKUEA 相同，在 `epoch > 2` 时继续更新 `self.rank` 和 `self.weighted`

**修复后的代码**:
```python
if epoch==1:
    # ... 初始化
elif epoch==2:
    # ... 第一次更新
elif epoch > 2:
    # 在 epoch > 2 时，继续更新 popular items 的选择（基于 embedding 变化）
    if self.old_items_emb is not None:
        delta_norm = (new_items_emb-self.old_items_emb).norm(2, dim=-1, keepdim=True)
        delta_norm[self._target_] = - (1 << 10)
        _, self.rank = torch.topk(delta_norm, args.size, dim=0)
        denominator = np.sum(np.arange(args.size, 0, -1))
        self.weighted = torch.tensor(np.arange(args.size, 0, -1)/denominator).to(items_emb.device)
        self.old_items_emb = new_items_emb.clone().detach()

# 确保 self.rank 和 self.weighted 已初始化
if self.rank is None:
    # ... 初始化逻辑
if self.weighted is None:
    # ... 初始化逻辑
```

## 验证方法

修复后，应该能够观察到：

1. **不同 N 值的结果应该不同**：对于 PIECKUEA 和 PIECKIPE 攻击方法，不同的 N 值应该产生不同的结果
2. **每个 epoch 的 popular items 选择会更新**：在训练过程中，popular items 的选择会随着 embedding 的变化而更新
3. **A-hum、A-ra 和 PipAttackEB 的结果不受 N 值影响**：这些攻击方法不使用 popular items，所以结果应该与 N 值无关（这是预期的行为）

## 注意事项

1. **A-hum 和 A-ra 攻击方法**：这些攻击方法不使用 popular items，所以 `args.size` 参数不应该影响它们。如果需要测试这些攻击方法对 N 值的敏感性，可能需要修改攻击方法的实现逻辑。

2. **PipAttackEB 攻击方法**：同样不使用 popular items，所以 `args.size` 参数不应该影响它。

3. **实验重新运行**：修复后，需要重新运行实验才能看到正确的结果。

## 修复文件

- `DL_FRS/attack.py`: 修复了 PIECKUEA 和 PIECKIPE 的 popular items 更新逻辑

## 日期

2024-12-09

