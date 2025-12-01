import argparse
import torch.cuda as cuda



def parse_args():

    parser = argparse.ArgumentParser(description="Run Recommender Model.")
    parser.add_argument('-d', '--defense', '--NoDefense', default='NoDefense', choices=['NoDefense', 'NormBound', 'Bulyan', 'TrimmedMean', 'Krum', 'MultiKrum', 'Median', 'Regula', 'Ours'])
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

    return parser.parse_args()


args = parse_args()
