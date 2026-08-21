# PIECK

> **来源与授权 / Attribution & License**
>
> 本仓库基于 [junzhang-zj/PIECK](https://github.com/junzhang-zj/PIECK)（Jun Zhang 等，浙江大学，MIT License）fork / 衍生而来。
> 本仓库在保留原项目与 MIT 许可的基础上，新增了 `DL_FRS/detection/`（检测层）、`DL_FRS/Attack/`（Spattack 攻击）、实验脚本与文档等研究内容。
> 原始项目：*Preventing the Popular Item Embedding Based Attack in Federated Recommendations* (PIECK)；许可协议见 [LICENSE](LICENSE)。
>
> This repository is a fork/derivative of [junzhang-zj/PIECK](https://github.com/junzhang-zj/PIECK) (Jun Zhang et al., Zhejiang University), licensed under the MIT License. Additional research content (detection layer, Spattack attack, experiment scripts, and documentation) is added on top of the original work.

Preventing the Popular Item Embedding Based Attack in Federated Recommendations
![Overview](./asset/fram.png)

## Requirements

- PyTorch
- NumPy

## Files
### MF-FRS/DL-FRS
- parese.py: Hyperparameter setting for PIECK.
- attack.py: malicious users
- client.py: benign users & benign users with defense
- server.py: server aggregation and defense
- defense.py: federated defenses
- data.py: data process
- evaluate.py: ER@K & HR@K
- main: Core code for PIECK, Logic, and interaction throughout the pipeline.

## Usage

1. Download ML-100K, ML-1M, and AZ datasets or Execute the program default download; 
2. Set parameters in parese.py;
3. Execute main.py to run the PIECK.
