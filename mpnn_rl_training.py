import argparse
import copy
import logging
import os
import os.path
import time
import numpy as np
from datetime import datetime
import matplotlib

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import torch

from rdkit import Chem
from rdkit.Chem import AllChem

from proteinmpnn.protein_mpnn_utils import StructureDatasetPDB, ProteinMPNN
from proteinmpnn.protein_mpnn_utils import _scores, tied_featurize, parse_PDB, _S_to_seq
from proteinmpnn.training.model_utils import get_std_opt
from mpnn_rl_utils import get_score_from_utils

logging.basicConfig(level=logging.INFO)
torch.autograd.set_detect_anomaly(True)
device = torch.device("cuda:0" if (torch.cuda.is_available()) else "cpu")

num_layers = 3



def thread_mpnn_seq(self, binder_seq):
    pass


# 得到序列的分数，输入S_sample是tensor，形状[B, L],
# 返回打分[B]
def get_custom_score(args, S_samples, pdb_filepath, masked_chain_length_list_list, masked_list_list):
    seqs=[]
    for S_sample in S_samples: 
        temp_list = S_sample.tolist()[0]
        alphabet = 'ACDEFGHIKLMNPQRSTVWYX'
        seq = ''.join([alphabet[c] for c in temp_list])  #还原成字母序列
    
        masked_chain_length_list = masked_chain_length_list_list[0]
        masked_list = masked_list_list[0]
        start = 0
        end = 0
        list_of_AAs = []
        for mask_l in masked_chain_length_list:
            end += mask_l
            list_of_AAs.append(seq[start:end])
            start = end
    
        seq = "".join(list(np.array(list_of_AAs)[np.argsort(masked_list)]))
        l0 = 0
        for mc_length in list(np.array(masked_chain_length_list)[np.argsort(masked_list)])[:-1]:
            l0 += mc_length
            seq = seq[:l0] + '/' + seq[l0:]
            l0 += 1
    
        logging.info(f"current seq is {seq}")
    
        if '/' in seq:
            seq = seq.split('/')[0]    # 只取第一条链
        seqs.append(seq)
    scores = get_score_from_utils(seqs, pdb_filepath, args.score_file_path)
    return torch.stack(scores)


def get_loss_likelihood(log_probs, seq, mask):
    criterion = torch.nn.NLLLoss(reduction='none')
    loss = criterion(
        log_probs.contiguous().view(-1, log_probs.size(-1)),
        seq.contiguous().view(-1)
    ).view(seq.size())
    scores = torch.sum(loss * mask, dim=-1) / torch.sum(mask, dim=-1)
    return scores


# 获取全部的.pdb文件的路径
def get_all_pdb_files(folder_path: str):
    if not os.path.isdir(folder_path):
        logging.info(f"Error: {folder_path} is not a valid directory.")
        return []

    result = []
    for file_name in os.listdir(folder_path):
        if file_name.endswith(".pdb"):
            file_path = os.path.join(folder_path, file_name)
            result.append(file_path)

    return result


def get_action_model(checkpoint_path: str, args):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = ProteinMPNN(ca_only=args.ca_only, num_letters=21, node_features=args.hidden_dim,
                        edge_features=args.hidden_dim,
                        hidden_dim=args.hidden_dim, num_encoder_layers=num_layers, num_decoder_layers=num_layers,
                        augment_eps=args.backbone_noise, k_neighbors=checkpoint['num_edges'])
    model.to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    for param in model.parameters():
        param.requires_grad = True
    return model


def get_prior_model(checkpoint_path: str, args):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = ProteinMPNN(ca_only=args.ca_only, num_letters=21, node_features=args.hidden_dim,
                        edge_features=args.hidden_dim,
                        hidden_dim=args.hidden_dim, num_encoder_layers=num_layers, num_decoder_layers=num_layers,
                        augment_eps=args.backbone_noise, k_neighbors=checkpoint['num_edges'])
    model.to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    # 模型冻结全部参数，防止模型更新
    for param in model.parameters():
        param.requires_grad = False
    return model


def get_agent_model(checkpoint_path: str, args):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = ProteinMPNN(ca_only=args.ca_only, num_letters=21, node_features=args.hidden_dim,
                        edge_features=args.hidden_dim,
                        hidden_dim=args.hidden_dim, num_encoder_layers=num_layers, num_decoder_layers=num_layers,
                        augment_eps=args.backbone_noise, k_neighbors=checkpoint['num_edges'])
    model.to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    for param in model.parameters():
        param.requires_grad = False
    return model


# 获取某个pdb文件的数据
def get_pdb_data(pdb_file_path: str):
    pdb_dict_list = parse_PDB(pdb_file_path, ca_only=args.ca_only)
    dataset = StructureDatasetPDB(pdb_dict_list, truncate=None, max_length=args.max_length)
    all_chain_list = [item[-1:] for item in list(pdb_dict_list[0]) if item[:9] == 'seq_chain']  # ['A','B', 'C',...]
    designed_chain_list = all_chain_list
    fixed_chain_list = [letter for letter in all_chain_list if letter not in designed_chain_list]
    chain_id_dict = {}
    chain_id_dict[pdb_dict_list[0]['name']] = (designed_chain_list, fixed_chain_list)

    return dataset, chain_id_dict


def get_training_seeddata(folder_path: str):
    result = []
    filepath_list = get_all_pdb_files(folder_path)
    for file in filepath_list:
        dataset, chain_id_dict = get_pdb_data(file)
        result.append((dataset, chain_id_dict))
    return result, filepath_list


def main(args):
    temperature = float(args.sampling_temp)
    sigma = float(args.sigma)
    NUM_BATCHES = args.num_seq_per_target // args.batch_size
    BATCH_COPIES = args.batch_size

    omit_AAs_list = args.omit_AAs
    alphabet = 'ACDEFGHIKLMNPQRSTVWYX'
    alphabet_dict = dict(zip(alphabet, range(21)))
    omit_AAs_np = np.array([AA in omit_AAs_list for AA in alphabet]).astype(np.float32)
    bias_AAs_np = np.zeros(len(alphabet))

    device = torch.device("cuda:0" if (torch.cuda.is_available()) else "cpu")

    # 新建模型权重结果文件夹
    path_for_outputs_weights = args.path_for_outputs_weights
    outputs_folder = f"{path_for_outputs_weights}/{args.model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    if not os.path.exists(outputs_folder):
        os.makedirs(outputs_folder)

    checkpoint_path = f'{args.path_to_model_weights}/{args.model_name}.pt'
    checkpoint = torch.load(checkpoint_path, map_location=device)
    num_edges =checkpoint['num_edges']
    # prior和agent模型
    prior = get_prior_model(checkpoint_path, args)
    agent = get_agent_model(checkpoint_path, args)
    action = get_agent_model(checkpoint_path, args)
    prior.eval()
    agent.eval()
    action.train()

    if 'step' in checkpoint:
        total_step = checkpoint['step']
    else:
        total_step = 0
    optimizer = get_std_opt(agent.parameters(), args.hidden_dim, total_step)

    if 'optimizer_state_dict' in checkpoint:
        optimizer.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    pdb_datas, filepath_list = get_training_seeddata(args.pdb_path)
    epoch_sequences_dict = {}  # 记录采样的sample序列

    # 训练代码
    logging.info(f"Starting RL training with ProteinMPNN")
    start_time = time.time()

    epoch_losses = []
    losses = []
    for step in range(args.n_steps):
        for i in range(len(filepath_list)):
            (dataset, chain_id_dict) = pdb_datas[i]
            filepath = filepath_list[i]

            for index, protein in enumerate(dataset):
                # 准备特征
                batch_clones = [copy.deepcopy(protein) for i in range(BATCH_COPIES)]
                X, S, mask, lengths, chain_M, chain_encoding_all, chain_list_list, visible_list_list, masked_list_list, masked_chain_length_list_list, chain_M_pos, omit_AA_mask, residue_idx, dihedral_mask, tied_pos_list_of_lists_list, pssm_coef, pssm_bias, pssm_log_odds_all, bias_by_res_all, tied_beta = tied_featurize(
                    batch=batch_clones, device=device, chain_dict=chain_id_dict, fixed_position_dict=None,
                    omit_AA_dict=None, tied_positions_dict=None, pssm_dict=None, bias_by_res_dict=None,
                    ca_only=args.ca_only)

                randn_1 = torch.randn(chain_M.shape, device=X.device)  # 模型prior和action用，loss计算同一randn
                randn_2 = torch.randn(chain_M.shape, device=X.device)  # agent采样用，单独randn

                # 生成序列，采样
                samples_seq=[]
                samples_log=[]
                for j in range(NUM_BATCHES):
                    with torch.no_grad():
                        sample_dict = agent.sample_for_mpnn(X, randn_2, S, chain_M, chain_encoding_all, residue_idx,
                                                            mask=mask, temperature=temperature, omit_AAs_np=omit_AAs_np,
                                                            bias_AAs_np=bias_AAs_np, chain_M_pos=chain_M_pos,
                                                            omit_AA_mask=omit_AA_mask, pssm_coef=pssm_coef,
                                                            pssm_bias=pssm_bias, pssm_multi=args.pssm_multi,
                                                            pssm_log_odds_flag=bool(args.pssm_log_odds_flag),
                                                            pssm_log_odds_mask=None,
                                                            pssm_bias_flag=bool(args.pssm_bias_flag),
                                                            bias_by_res=bias_by_res_all)
                    S_sample = sample_dict["S"]

                    # prior不更新梯度，计算loss
                    with torch.no_grad():
                        prior_log_probs = prior(X, S_sample, mask, chain_M * chain_M_pos, residue_idx,
                                                chain_encoding_all,
                                                randn_1, use_input_decoding_order=True,
                                                decoding_order=sample_dict["decoding_order"])

                    action_log_probs = action(X, S_sample, mask, chain_M * chain_M_pos, residue_idx,
                                              chain_encoding_all,
                                              randn_1, use_input_decoding_order=True,
                                              decoding_order=sample_dict["decoding_order"])

                    # 如果需要，记录每步采样的序列
                    epoch_sequences_dict[step] = S_sample

                    prior_likelihood_val = get_loss_likelihood(prior_log_probs, S, mask * chain_M * chain_M_pos)
                    action_likelihood_val = get_loss_likelihood(action_log_probs, S, mask * chain_M * chain_M_pos)
                    samples_seq.append(S_sample)   
                    samples_log.append([prior_likelihood_val,action_likelihood_val])  
                    # 通过打分函数计算蛋白序列的得分（比如折叠稳定性、功能等指标）

                score_summary = get_custom_score(args, samples_seq, filepath, masked_chain_length_list_list, masked_list_list)
                for j in range(NUM_BATCHES): 
                    # 计算增强似然：prior_likelihood + σ * score, score是一个张量
                    augmented_likelihood_val= samples_log[j][0] + sigma * score_summary[j].abs().sum().item()                       
                    logging.info(f"training info: step {step}, data index {index}, sample num {j}, \nprior_likelihood_val: {samples_log[j][0]}, score_summary: {score_summary[j]}, augmented_likelihood_val: {augmented_likelihood_val}, action_likelihood_val: {samples_log[j][1]}.")                
                    # 计算损失：agent 似然与增强似然之间的均方差
                    loss = torch.pow((augmented_likelihood_val - samples_log[j][1]), 2)
                    loss = loss.mean()
                    epoch_losses.append(loss)
                    loss.requires_grad_(True)
                    logging.info(f"training info: step {step}, data index {index}, sample num {j}, loss: {loss}.")
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

        losses_temp = [loss.detach().cpu().numpy() for loss in epoch_losses]
        losses.append(np.mean(losses_temp))

        if (step + 1) % 3 == 0:
            state= {'model_state_dict': action.state_dict(),
                    'num_edges' : num_edges
                    }
            torch.save(state, f"model_epoch_{step}.pt")

    # plt.figure(figsize=(10, 6))
    # epochs = range(1, n_steps + 1)
    # plt.plot(epochs, losses, label="Train Loss")
    # plt.xlabel("Epoch")
    # plt.ylabel("Loss")
    # plt.title("Loss Curves for Data Sets")
    # plt.legend()
    # plt.show()


if __name__ == "__main__":
    argparser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    argparser.add_argument("--suppress_print", type=int, default=0, help="0 for False, 1 for True")

    argparser.add_argument("--ca_only", action="store_true", default=False,
                           help="Parse CA-only structures and use CA-only models (default: false)")
    argparser.add_argument("--path_to_model_weights", type=str, default="", help="Path to model weights folder;")
    argparser.add_argument("--model_name", type=str, default="v_48_020",
                           help="ProteinMPNN model name: v_48_002, v_48_010, v_48_020, v_48_030; v_48_010=version with 48 edges 0.10A noise")
    argparser.add_argument("--use_soluble_model", action="store_true", default=False,
                           help="Flag to load ProteinMPNN weights trained on soluble proteins only.")

    argparser.add_argument("--seed", type=int, default=0, help="If set to 0 then a random seed will be picked;")

    argparser.add_argument("--save_score", type=int, default=0,
                           help="0 for False, 1 for True; save score=-log_prob to npy files")
    argparser.add_argument("--save_probs", type=int, default=0,
                           help="0 for False, 1 for True; save MPNN predicted probabilites per position")

    argparser.add_argument("--score_only", type=int, default=0,
                           help="0 for False, 1 for True; score input backbone-sequence pairs")
    argparser.add_argument("--path_to_fasta", type=str, default="",
                           help="score provided input sequence in a fasta format; e.g. GGGGGG/PPPPS/WWW for chains A, B, C sorted alphabetically and separated by /")

    argparser.add_argument("--conditional_probs_only", type=int, default=0,
                           help="0 for False, 1 for True; output conditional probabilities p(s_i given the rest of the sequence and backbone)")
    argparser.add_argument("--conditional_probs_only_backbone", type=int, default=0,
                           help="0 for False, 1 for True; if true output conditional probabilities p(s_i given backbone)")
    argparser.add_argument("--unconditional_probs_only", type=int, default=0,
                           help="0 for False, 1 for True; output unconditional probabilities p(s_i given backbone) in one forward pass")

    argparser.add_argument("--backbone_noise", type=float, default=0.00,
                           help="Standard deviation of Gaussian noise to add to backbone atoms")
    argparser.add_argument("--num_seq_per_target", type=int, default=1,
                           help="Number of sequences to generate per target")
    argparser.add_argument("--batch_size", type=int, default=1,
                           help="Batch size; can set higher for titan, quadro GPUs, reduce this if running out of GPU memory")
    argparser.add_argument("--max_length", type=int, default=200000, help="Max sequence length")
    argparser.add_argument("--sampling_temp", type=str, default="0.1",
                           help="A string of temperatures, 0.2 0.25 0.5. Sampling temperature for amino acids. Suggested values 0.1, 0.15, 0.2, 0.25, 0.3. Higher values will lead to more diversity.")

    argparser.add_argument("--out_folder", type=str, help="Path to a folder to output sequences, e.g. /home/out/")
    argparser.add_argument("--pdb_path", type=str, default='', help="Path to a single PDB to be designed")
    argparser.add_argument("--pdb_path_chains", type=str, default='',
                           help="Define which chains need to be designed for a single PDB ")
    argparser.add_argument("--jsonl_path", type=str, help="Path to a folder with parsed pdb into jsonl")
    argparser.add_argument("--chain_id_jsonl", type=str, default='',
                           help="Path to a dictionary specifying which chains need to be designed and which ones are fixed, if not specied all chains will be designed.")
    argparser.add_argument("--fixed_positions_jsonl", type=str, default='',
                           help="Path to a dictionary with fixed positions")
    argparser.add_argument("--omit_AAs", type=list, default='X',
                           help="Specify which amino acids should be omitted in the generated sequence, e.g. 'AC' would omit alanine and cystine.")
    argparser.add_argument("--bias_AA_jsonl", type=str, default='',
                           help="Path to a dictionary which specifies AA composion bias if neededi, e.g. {A: -1.1, F: 0.7} would make A less likely and F more likely.")

    argparser.add_argument("--bias_by_res_jsonl", default='', help="Path to dictionary with per position bias.")
    argparser.add_argument("--omit_AA_jsonl", type=str, default='',
                           help="Path to a dictionary which specifies which amino acids need to be omited from design at specific chain indices")
    argparser.add_argument("--pssm_jsonl", type=str, default='', help="Path to a dictionary with pssm")
    argparser.add_argument("--pssm_multi", type=float, default=0.0,
                           help="A value between [0.0, 1.0], 0.0 means do not use pssm, 1.0 ignore MPNN predictions")
    argparser.add_argument("--pssm_threshold", type=float, default=0.0,
                           help="A value between -inf + inf to restric per position AAs")
    argparser.add_argument("--pssm_log_odds_flag", type=int, default=0, help="0 for False, 1 for True")
    argparser.add_argument("--pssm_bias_flag", type=int, default=0, help="0 for False, 1 for True")

    argparser.add_argument("--tied_positions_jsonl", type=str, default='',
                           help="Path to a dictionary with tied positions")

    argparser.add_argument("--hidden_dim", type=int, default=128, help="hidden model dimension")
    argparser.add_argument("--path_for_outputs_weights", type=str, default="./exp_020",
                           help="path for logs and model weights")
    argparser.add_argument("--score_file_path", type=str, default='', help="Path to score file")
    argparser.add_argument("--sigma", type=float, default=0.05, help="rl learning sigma argument")
    argparser.add_argument("--n_steps", type=int, default=1000, help="rl learning steps") 
    args = argparser.parse_args()
    main(args)
