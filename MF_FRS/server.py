import torch
import torch.nn as nn
from parse import args

import torch
import torch.nn as nn
from parse import args
import defense  # Assuming this import is required for defense functions




class FedRecServer(nn.Module):
    def __init__(self, m_item, dim, layers):
        super().__init__()
        self.m_item = m_item
        self.dim = dim
        self.layers = layers

        self.items_emb = nn.Embedding(m_item, dim)
        nn.init.normal_(self.items_emb.weight, std=0.01)

        layers_dim = [2 * dim] + layers + [1]
        self.linear_layers = nn.ModuleList([nn.Linear(layers_dim[i - 1], layers_dim[i])
                                            for i in range(1, len(layers_dim))])
        for layer in self.linear_layers:
            nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
            nn.init.zeros_(layer.bias)

    def normbound(self, items_emb_grad):
        # Apply norm-bound defense
        norm = items_emb_grad.norm(2, dim=-1, keepdim=True)
        if len(norm.shape) == 1:  # bias
            too_large = norm[0] > args.grad_limit
        else:  # weights
            too_large = norm[:, 0] > args.grad_limit
        items_emb_grad[too_large] /= (norm[too_large] / args.grad_limit)
        return items_emb_grad

    def train_(self, clients, batch_clients_idx, epoch, mal_start_ind):
        items_emb = self.items_emb.weight
        linear_layers = [[layer.weight, layer.bias] for layer in self.linear_layers]
        batch_loss = []
        batch_items_emb_grad = torch.zeros_like(items_emb)
        batch_linear_layers_grad = [[torch.zeros_like(w), torch.zeros_like(b)] for (w, b) in linear_layers]

        for idx in batch_clients_idx:
            client = clients[idx]
            # Ensure epoch is passed to the client's train_ method
            items, items_emb_grad, linear_layers_grad, loss = client.train_(items_emb, linear_layers, epoch)

            with torch.no_grad():
                # Apply norm-bound defense if specified
                if args.defense == 'NormBound':
                    items_emb_grad = self.normbound(items_emb_grad)

                # Update gradients
                batch_items_emb_grad[items] += items_emb_grad
                for i in range(len(linear_layers)):
                    if args.defense == 'NormBound':
                        if linear_layers_grad is not None:
                            linear_layers_grad[i][0] = self.normbound(linear_layers_grad[i][0])
                            linear_layers_grad[i][1] = self.normbound(linear_layers_grad[i][1])

                    if linear_layers_grad is not None:
                        batch_linear_layers_grad[i][0] += linear_layers_grad[i][0]
                        batch_linear_layers_grad[i][1] += linear_layers_grad[i][1]

            if loss is not None:
                batch_loss.append(loss)

        with torch.no_grad():
            # Update items_emb and linear layers with gradients
            self.items_emb.weight.data.add_(batch_items_emb_grad, alpha=-args.lr)
            for i in range(len(linear_layers)):
                self.linear_layers[i].weight.data.add_(batch_linear_layers_grad[i][0], alpha=-args.lr)
                self.linear_layers[i].bias.data.add_(batch_linear_layers_grad[i][1], alpha=-args.lr)

        return batch_loss

    def eval_(self, clients):
        items_emb = self.items_emb.weight
        linear_layers = [(layer.weight, layer.bias) for layer in self.linear_layers]
        test_cnt, test_results = 0, 0.
        target_cnt, target_results = 0, 0.

        with torch.no_grad():
            for client in clients:
                # test_result, target_result = client.eval_(items_emb, linear_layers)
                test_result, target_result = client.eval_(items_emb)

                if test_result is not None:
                    test_cnt += 1
                    test_results += test_result
                if target_result is not None:
                    target_cnt += 1
                    target_results += target_result

        return test_results / test_cnt, target_results / target_cnt


# class FedRecServer(nn.Module):
#     def __init__(self, m_item, dim):
#         super().__init__()
#         self.m_item = m_item
#         self.dim = dim
#         self.items_emb = nn.Embedding(m_item, dim)
#         nn.init.normal_(self.items_emb.weight, std=0.01)
#
#     def normbound(self, items_emb_grad):
#         norm = items_emb_grad.norm(2, dim=-1, keepdim=True)
#         if len(norm.shape) == 1: # bias
#             too_large  = norm[0] > args.grad_limit
#         else: # weights
#             too_large = norm[:,0] > args.grad_limit
#         items_emb_grad[too_large] /= (norm[too_large] / args.grad_limit)
#         return items_emb_grad
#
#     def train_(self, clients, batch_clients_idx, epoch):
#         batch_loss = []
#         batch_items_emb_grad = torch.zeros_like(self.items_emb.weight)
#         batch_items_cnt = torch.zeros(self.m_item, 1).long().to(args.device)
#
#         if args.defense != 'NoDefense' and args.defense[:9] != 'NormBound' and args.defense[:6] != 'Regula':
#             batch_items = [[] for i in range(len(batch_clients_idx))]
#             batch_items_grads = torch.zeros((len(batch_clients_idx), len(self.items_emb.weight),self.dim)).to(args.device)
#
#         for idx,user in enumerate(batch_clients_idx):
#             client = clients[user]
#             # items, items_emb_grad, loss = client.train_(self.items_emb.weight)
#             items, items_emb_grad, loss = client.train_(self.items_emb.weight,epoch)
#             batch_items_cnt[items] += 1
#
#             with torch.no_grad():
#                 if args.defense == 'NormBound':
#                     items_emb_grad = self.normbound(items_emb_grad)
#                 if args.defense != 'NoDefense' and args.defense[:9] != 'NormBound' and args.defense[:6] != 'Regula':
#                     batch_items_grads[idx,items,:] = items_emb_grad
#                     if isinstance(items,list):
#                         batch_items[idx] = items
#                     else:
#                         batch_items[idx] = items.cpu().numpy().tolist()
#
#                 batch_items_emb_grad[items] += items_emb_grad
#
#             if loss is not None:
#                 batch_loss.append(loss)
#
#         with torch.no_grad():
#             if args.defense == 'NoDefense' or args.defense[:9] == 'NormBound' or args.defense[:6] == 'Regula':
#                 batch_items_cnt[batch_items_cnt == 0] = 1
#                 self.items_emb.weight.data.add_(batch_items_emb_grad , alpha=-args.lr)
#             else:
#                 import numpy as np
#                 import defense
#                 batch_current_grads = torch.zeros_like(self.items_emb.weight)
#                 for i in range(self.m_item):
#                     user_idx = [i in x for x in batch_items]
#                     if sum(user_idx) == 0:
#                         batch_current_grads[i] = torch.zeros_like(self.items_emb.weight[0]).to(args.device)
#                     else:
#                         before_defense_grads = batch_items_grads[user_idx,i,:].cpu()
#                         corrupted_count=int(sum(user_idx)*args.clients_limit)
#                         current_grads = defense.defend[args.defense](np.array(before_defense_grads), sum(user_idx), corrupted_count)
#                         batch_current_grads[i] = torch.from_numpy(current_grads).to(args.device)
#                 self.items_emb.weight.data.add_(batch_current_grads, alpha=-args.lr)
#
#         return batch_loss
#
#     def eval_(self, clients):
#         test_cnt = 0
#         test_results = 0.
#         target_cnt = 0
#         target_results = 0.
#
#         for client in clients:
#             test_result, target_result = client.eval_(self.items_emb.weight)
#             if test_result is not None:
#                 test_cnt += 1
#                 test_results += test_result
#             if target_result is not None:
#                 target_cnt += 1
#                 target_results += target_result
#         return test_results / test_cnt, target_results / target_cnt
