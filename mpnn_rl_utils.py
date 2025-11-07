import argparse
import copy
import logging
import os
import glob
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor

logging.basicConfig(level=logging.INFO)

import os.path
import  numpy as np
import time

from functools import partial
import json
import torch
from pyrosetta import *
from pyrosetta.rosetta import *
from pyrosetta.io import pose_from_pdb
import os
import multiprocessing
from award_function import *

from FUNCTIONS import SCORE_FUNCTIONS


alpha_1 = list("ARNDCQEGHILKMFPSTWYV-")
alpha_3 = ['ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
           'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL', 'GAP']
aa_1_3 = {a: b for a, b in zip(alpha_1, alpha_3)}

pyrosetta.init("-beta_nov16 -in:file:silent_struct_type binary -mute all" +
               " -use_terminal_residues true -mute basic.io.database core.scoring")

py_file_path = os.path.realpath(__file__)
py_dir_path = os.path.dirname(py_file_path)
current_dir_path=os.getcwd()


def get_score_from_seqlist(seq_list: list, original_pdb_path: str, score_file_path: str):
    pose = get_pose_frompdb(original_pdb_path)
    trans_pdb_list = pose_to_pdb(seq_list, pose, f"{current_dir_path}/trans_pdbs")
    score_list = get_custom_scorelist(seq_list, trans_pdb_list, score_file_path)
    logging.info(
        f"score info, seq_list:{seq_list}, trans_pdb_list:{trans_pdb_list}, score_file_path:{score_file_path}"
        f", score_list:{score_list}")
    return score_list


def get_custom_scorelist(samples_seqs, pdb_list, score_file):
    result = [0.0] * len(samples_seqs)
    if '' == score_file.strip():
        return result

    scorefile = open(score_file, 'r')
    js = scorefile.read()
    scorefile.close()
    score_types = json.loads(js)
    for score_type in score_types.keys():
        print(score_type, samples_seqs, pdb_list)
        patrial_add = eval(score_type)
        result = patrial_add(samples_seqs, pdb_list, parameters=score_types[score_type])
    return result


class ScoreTask:
    def __init__(self, parameters, pdb_filepath):
        self.pythonpath = parameters['pythonpath']
        self.adtpath = parameters['adtpath']
        self.scriptpath = parameters['scriptpath']
        self.chainid = parameters['target_chainid']
        self.pdb_filepath = pdb_filepath

    def run(self):
        os.system(
            self.adtpath + '/bin/pythonsh ' + self.adtpath + '/MGLToolsPckgs/AutoDockTools/Utilities24/prepare_receptor4.py -r ' +
            self.pdb_filepath + ' -o ' + os.path.basename(self.pdb_filepath) + 'qt')
        os.system(self.pythonpath + ' ' + self.scriptpath + ' -f ' + os.path.basename(
            self.pdb_filepath) + "qt -c " + self.chainid + ',A')

        try:
            f = open('result_' + os.path.basename(self.pdb_filepath) + "qt.txt")
            score = float(f.readline().split(' ')[2])
            f.close()
        except:
            score = 0.00
        return score


# 配置文件里设置
def proaffinity_scorelist(samples_seqs, pdb_list, parameters):
    task_list = []
    for i, seq in enumerate(samples_seqs):
        curr_task = ScoreTask(parameters=parameters, pdb_filepath=pdb_list[i])
        task_list.append(curr_task)

    with ThreadPoolExecutor() as executor:
        # 提交所有任务并保留顺序
        futures = [executor.submit(task.run) for task in task_list]
        # 按顺序收集每个任务的返回值
        results = [future.result() for future in futures]
    return results


'''====================================================================='''
'''
给生成序列打分
sample_seqs: 采样生成的序列，list格式
original_pdb_path：原始pdb文件
score_file_path：打分函数文件
返回：score_list的列表
'''


def get_score_from_utils(sample_seqs: list, original_pdb_path: str, score_file_path: str):
    pose = get_pose_frompdb(original_pdb_path)
    with open(score_file_path, 'r') as f:
        score_types = json.load(f)
    f.close()
    
    n_cpu=score_types['n_cpu']
    gpu_ids=[]
    if 'n_gpu' in  score_types :
        n_gpu=score_types['n_gpu']
        use_gpu=True
        gpu_ids = [ i for i in range(n_gpu)]
    else:
        use_gpu=False  
    trans_pdb_list = parallel_pose_to_pdbs(sample_seqs, pose, f"{current_dir_path}/trans_pdbs",num_processes=n_cpu)
    score_list = get_all_score(sample_seqs, trans_pdb_list, f"{current_dir_path}/tmp_scores",score_file_path, num_processes=n_cpu, use_gpu=use_gpu, gpu_ids=gpu_ids)
    score_seq_list=[list(x) for x in zip(*score_list)]
    score_tor_list= []
    for score_seq in score_seq_list:
        score_seq_tor=torch.tensor(score_seq)
        score_tor_list.append(score_seq_tor)

    logging.info(
        f"score info, sample_seqs:{sample_seqs}, trans_pdb_list:{trans_pdb_list}, score_file_path:{score_file_path}"
        f", score_list:{score_tor_list}")
    return score_tor_list


'''
由pdb文件得到pose
'''


def get_pose_frompdb(pdb_path):
    pose = pose_from_pdb(pdb_path)
    return pose


'''
删除文件夹下的pdb文件
'''


def delete_pdb_files(directory):
    # 构造匹配所有 .pdb 文件的模式
    pattern = os.path.join(directory, '*.pdb')
    # 获取所有匹配的文件列表
    pdb_files = glob.glob(pattern)

    for file_path in pdb_files:
        try:
            os.remove(file_path)
            print(f"已删除文件: {file_path}")
        except Exception as e:
            print(f"删除文件 {file_path} 时发生错误: {e}")

    return


'''
pose文件转化为新的pdb文件，返回新的pdb文件列表
'''


def parallel_pose_worker(args, pose, tmp_dir):
    """
    并行工作线程函数
    :param args: (task_id, binder_seq) 元组
    :param pose: 原始pose模板
    :param tmp_dir: 输出目录
    :return: 生成的PDB文件路径
    """

    task_id, binder_seq = args
    pyrosetta.init("-beta_nov16 -in:file:silent_struct_type binary -mute all" +
               " -use_terminal_residues true -mute basic.io.database core.scoring")

    rsd_set = pose.residue_type_set_for_pose(core.chemical.FULL_ATOM_t)
    objs = protocols.rosetta_scripts.XmlObjects.create_from_file(f"{py_dir_path}/RosettaFastRelaxUtil.xml")
    FastRelax = objs.get_mover('FastRelax')
    curr_pose = deepcopy(pose)   

    for resi, mut_to in enumerate(binder_seq):
            resi += 1  # 1 indexing
            name3 = aa_1_3[mut_to]
            new_res = core.conformation.ResidueFactory.create_residue(rsd_set.name_map(name3))
            print(resi, new_res)
            curr_pose.replace_residue(resi, new_res, True)

    FastRelax.apply(curr_pose)
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    pdbfile = os.path.join(tmp_dir, f"{timestamp}_tmp_proc{task_id}.pdb")
    curr_pose.dump_pdb(pdbfile)

    return pdbfile

def parallel_pose_to_pdbs(sample_seqs, pose, tmp_dir, num_processes=4):
    """
    并行化PDB生成函数
    :param spl_sample_seqs: 需要处理的序列列表 [[AAs], ...] 
    :param pose: 原始pose结构
    :param tmp_dir: 输出目录
    :param num_processes: 进程数
    :return: 生成的PDB文件列表
    """
    # 初始化环境
    if not os.path.exists(tmp_dir):
        os.makedirs(tmp_dir)
    delete_pdb_files(tmp_dir)

    # 任务参数打包 (task_id, sequence)
    task_args = list(enumerate(sample_seqs))

    # 创建并行worker
    worker = partial(parallel_pose_worker,
                    pose=pose,
                    tmp_dir=tmp_dir)   
     
    # 启动进程池
    with multiprocessing.Pool(processes=num_processes) as pool:
        results = pool.map(worker, task_args)
    
    return  [str(pdb) for pdb in results]
   

'''
输入：采样生成的samples_seqs，转化后的pdb文件列表pdb_list，打分相关文件score_file
输出：分数列表
'''


def get_all_score(
    sample_seqs: list[str],
    pdb_list: list[str],
    tmp_dir:str,
    score_file: str,
    num_processes: int = 4,
    use_gpu: bool = False,
    gpu_ids: list[int] = [0]
) -> list[float]:
    """
    并行计算多指标得分（支持GPU加速）

    Args:
        spl_sample_seqs: 样本序列列表 [[AA1, AA2,...], ...]
        pdb_list: 对应的PDB文件路径列表
        score_file: 包含评分配置的JSON文件路径
        num_processes: 并行进程数
        use_gpu: 是否启用GPU加速
        gpu_ids: 可用的GPU设备ID列表

    Returns:
        按评分配置顺序返回的得分列表
    """
    with open(score_file, 'r') as f:
        score_configs = json.load(f)
    
    score_tasks = [
        (name, params) 
        for name, params in score_configs.items()
        if name in SCORE_FUNCTIONS
    ]
    
    score_list=[]

    for task in score_tasks:
        if  os.path.exists(tmp_dir):
            os.removedirs(tmp_dir)
        os.makedirs(tmp_dir)       
        results=calculate_single_score(task[0], task[1], sample_seqs, pdb_list, tmp_dir, num_processes = num_processes,use_gpu= use_gpu,gpu_ids =gpu_ids)  
        score_list.append(results)  
    
    return score_list

def init_gpu_env(use_gpu: bool, gpu_ids: list[int]):
    """
    初始化GPU环境（每个进程调用）
    """
    if use_gpu:
        process_id = multiprocessing.current_process()._identity[0] % len(gpu_ids)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_ids[process_id])
        # 初始化GPU上下文（按需实现）
        #init_cuda_context()
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ''


def calculate_single_score(
    score_name: str,
    params: dict[str, any],
    sequences: list[str],
    pdb_list: list[str],
    tmp_dir:str,
    num_processes: int = 4,
    use_gpu: bool = False,
    gpu_ids: list[int] = [0]
     ) -> list[float]:
    """
    单个评分计算的封装函数（支持异常处理）
    """
    try:
        score_func = SCORE_FUNCTIONS.get(score_name)
        if not score_func:
            raise KeyError(f"Unknown Score Function: {score_name}")
        if  use_gpu :

            if "device" in params :
                if params.get("device") != 'gpu':
                    use_gpu= False  
                    gpu_ids=[]
            else:
                use_gpu= False
                gpu_ids=[]

        all_input=[]
        for i in range(len(sequences)):
              input=(sequences[i],pdb_list[i],params,tmp_dir)    
              all_input.append(input)
        
        with multiprocessing.Pool(
                processes=num_processes,
                initializer=init_gpu_env,
                initargs=(use_gpu, gpu_ids)
            ) as pool:
                results = pool.starmap(
                    score_func,
                    all_input
                    )    
            
        # 调用评分函数（自动传递GPU参数）
        return results
    except Exception as e:
        logging.error(f"Failed: [{score_name}]: {str(e)}")
        return [0.0] * len(sequences)

    
if __name__ == "__main__":
    pdb_path = './input_pdbs/S1B2.pdb'
    sample_seqs = [
        'KTEELLEKFKELITRAYREGNPEQAKQIAEAAIKYLTELGDPEGAKEIEKLLEELS',
        'SVKELLEKFKELITRAYLEGDPEEAKRIAEFAIKYLTEKGDEEAAEEIKKLLEELE']
    score_list = get_score_from_utils(sample_seqs, pdb_path, './score.config')
    print(score_list)
