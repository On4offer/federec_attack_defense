import argparse
import torch.cuda as cuda



def parse_args():

    parser = argparse.ArgumentParser(description="Run Recommender Model.")
    parser.add_argument('-d', '--defense', '--NoDefense', default='NoDefense', choices=['NoDefense', 'NormBound', 'Bulyan', 'TrimmedMean', 'Krum', 'MultiKrum', 'Median', 'Regula', 'Ours', 'HiCS', 'UNION', 'ConDA', 'rCL4FedRec'])
    parser.add_argument('--grad_limit', type=float, default=0.5, help='Limit of l2-norm of item gradients.')
    parser.add_argument('--attack', nargs='?', default='PIECKUEA', help="Specify a attack method")
    parser.add_argument('--dim', type=int, default=8, help='Dim of latent vectors.')
    parser.add_argument('--layers', nargs='?', default='[8,8]', help="Dim of mlp layers.")
    parser.add_argument('--num_neg', type=int, default=1, help='Number of negative items.')
    parser.add_argument('--path', nargs='?', default='Data/', help='Input data path.')
    parser.add_argument('--dataset', nargs='?', default='AZ', help='Choose a dataset.')
    parser.add_argument('--device', nargs='?', default='cuda' if cuda.is_available() else 'cpu',
                        help='Which device to run the model.')

    parser.add_argument('--lr', type=float, default=5e-3, help='Learning rate.')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs.')
    parser.add_argument('--batch_size', type=int, default=256, help='Batch size.')
    parser.add_argument('--items_limit', type=int, default=30, help='Limit of items.')
    parser.add_argument('--clients_limit', type=float, default=0.05, help='Limit of proportion of malicious clients.')
    parser.add_argument('--size', type=int, default=10, help='mined popular items number')

    parser.add_argument('--part_percent', type=int, default=0, help='Proportion of attacker\'s prior knowledge.')
    parser.add_argument('--attack_lr', type=float, default=0.01, help='Learning rate on FedRecAttack.')
    parser.add_argument('--attack_batch_size', type=int, default=256, help='Batch size on FedRecAttack.')
    parser.add_argument('--attack_bal', type=float, default=0.5, help='loss balance.')
    
    parser.add_argument('--regula_size', type=int, default=10, help='Regula size.')
    parser.add_argument('--ipe_mu', type=float, default=4.5e+1, help='Defense.')
    parser.add_argument('--uea_mu', type=float, default=4.5e+1, help='Defense.')

    # 添加 contribution_threshold 参数
    parser.add_argument('--contribution_threshold', type=float, default=0.1, help='Threshold for client contribution')

    parser.add_argument('--gamma', type=float, default=1, help='Weight for KL term inside LEDG')
    parser.add_argument('--sigma', type=float, default=0.05, help='Std of Gaussian noise on server.')
    parser.add_argument('--count_alpha', type=float, default=0.5, help='Freq-normalization power: grad / count^alpha (server-side).')
    parser.add_argument('--seed', type=int, default=20220110, help='Random seed for reproducibility.')

    # === Spattack parameters ===
    parser.add_argument('--spattack_epsilon', type=float, default=1.0, help='Spattack perturbation magnitude')
    parser.add_argument('--spattack_mode', default='white', choices=['white', 'black', 'zero'], help='Spattack knowledge mode')
    parser.add_argument('--spattack_controlled_ratio', type=float, default=0.01, help='Ratio of items controlled by each Spattack client')
    # Spattack 对齐官方源码 (AAAI 2025) 参数
    parser.add_argument('--atk_start_epoch', type=int, default=0, help='Epoch starting Spattack-O/L attack (official code)')
    parser.add_argument('--spattack_sample_items', action='store_true',
                        help='Spattack D 变体: sample attacked items per malicious client by popularity (official code sample_items)')

    # === PoisonFRS parameters ===
    parser.add_argument('--poisonfrs_epsilon', type=float, default=1.0, help='PoisonFRS perturbation magnitude')

    # === PSMU parameters (SIGIR 2023 合成用户投毒) ===
    parser.add_argument('--psmu_alt_size', type=int, default=10, help='Number of alternative products per PSMU synthetic user')
    parser.add_argument('--psmu_steps', type=int, default=5, help='Local optimization steps for PSMU synthetic user')

    # === rCL4FedRec parameters (Sci China 2025，对齐论文：客户端 CL4FedRec Eq.6-11 + 服务端 Eq.14 正则化器) ===
    parser.add_argument('--rcl4fedrec_tau', type=float, default=0.2, help='温度 τ（论文 5.4 节 τ=0.2）')
    parser.add_argument('--rcl4fedrec_lambda', type=float, default=0.1, help='服务端正则化器权重 λ（每 epoch 一次，应用步进 v-=lr*λ*∇L_reg，见 server.update_item_regularizer）')
    parser.add_argument('--rcl4fedrec_eta', type=float, default=0.1, help='用户视图增强噪声 L2 范数 η（论文 Eq.6，η=0.1）')
    parser.add_argument('--rcl4fedrec_lambda1', type=float, default=0.5, help='用户对比损失权重 λ1（论文 Eq.11，λ1=0.5）')
    parser.add_argument('--rcl4fedrec_lambda2', type=float, default=0.5, help='物品对比损失权重 λ2（论文 Eq.11，λ2=0.5）')
    parser.add_argument('--rcl4fedrec_syn_users', type=int, default=60, help='服务端合成用户数 |U_syn|（论文 ML-1M=60）')
    parser.add_argument('--rcl4fedrec_syn_items', type=int, default=30, help='每个合成用户交互物品数 N（论文 N=30，按流行度采样）')
    parser.add_argument('--rcl4fedrec_syn_steps', type=int, default=1, help='Eq.5 合成用户每轮本地优化步数（论文未指定，本地默认 1）')
    parser.add_argument('--rcl4fedrec_hot_num', type=int, default=100, help='Eq.14 热门物品数（论文 Fig.2：交互数 top-100 为 hot）')
    parser.add_argument('--rcl4fedrec_sp_size', type=int, default=100, help='Eq.14 普通物品采样子集 V_sp 大小（论文未指定，本地默认 100）')

    # === Spattack Subgroup parameters (WWW 2026) ===
    parser.add_argument('--spattack_subgroup_size', type=int, default=50, help='Size of target subgroup items for Spattack Subgroup')
    # Spattack-Subgroup 对齐官方源码 (BUPT-GAMMA/Subgroup_Poison_Attack, arXiv:2507.06258)
    parser.add_argument('--sg_in_size', type=int, default=10, help='感兴趣物品数 m（官方 ML-100K/ML-1M=10）')
    parser.add_argument('--sg_group_size', type=int, default=10, help='每组近似用户数 G（官方 user_batch_size=10）')
    parser.add_argument('--sg_approx_steps', type=int, default=30, help='近似阶段本地优化步数 L（官方 generator_epochs=30）')
    parser.add_argument('--sg_margin', type=float, default=15.0, help='组间排斥 margin δ（官方 distance_margin=15）')
    parser.add_argument('--sg_sim_coef', type=float, default=0.1, help='目标&相关物品对齐权重 α（官方 similarity_coef=0.1）')
    parser.add_argument('--sg_cluster_num', type=int, default=30, help='聚类相关物品 top-k（官方 cluster_num=30）')
    parser.add_argument('--sg_epoch_coef', type=float, default=0.0005, help='官方代码附加 epoch 系数 epoch_coef')

    # === HiCS parameters (SIGIR 2023，对齐论文 Algorithm 3) ===
    parser.add_argument('--hics_topk_ratio', type=float, default=0.1, help='HiCS top-γ sparsification ratio (论文默认 10%)')

    # === UNION parameters (AAAI 2023，对齐官方 yflyl613/FedRec) ===
    parser.add_argument('--union_neg_num', type=int, default=15, help='UNION 对比学习负样本数 K（官方默认 15）')
    parser.add_argument('--union_alpha', type=float, default=1.0, help='UNION 对比学习损失权重 α（官方默认 1.0）')
    parser.add_argument('--union_sample_num', type=int, default=500, help='UNION 服务端均匀性估计的采样物品数（官方 AGG_SAMPLE_NUM=500）')
    parser.add_argument('--union_gap_samples', type=int, default=100, help='UNION GapStatistics null 分布采样次数（官方缓存 10000，本地简化）')

    # === ConDA parameters ===
    parser.add_argument('--conda_mc_samples', type=int, default=50, help='Monte Carlo samples for ConDA Shapley')

    # === Detection module parameters ===
    parser.add_argument('--enable_detection', action='store_true', help='Enable subgraph anomaly detection')
    parser.add_argument('--detection_interval', type=int, default=5, help='Detection evaluation interval (epochs)')
    parser.add_argument('--detection_contamination', type=float, default=0.1, help='Expected anomaly ratio')
    parser.add_argument('--subgraph_weight', type=float, default=0.4, help='Subgraph view weight in fusion')
    parser.add_argument('--spectral_weight', type=float, default=0.3, help='Spectral view weight in fusion')
    parser.add_argument('--behavioral_weight', type=float, default=0.3, help='Behavioral view weight in fusion')
    parser.add_argument('--n_eigenvalues', type=int, default=20, help='Number of eigenvalues for spectral detection')
    parser.add_argument('--behavior_window', type=int, default=5, help='Behavioral history window size')

    return parser.parse_args()


args = parse_args()
