#!/bin/bash
#SBATCH -p A100
#SBATCH --mem=32g
#SBATCH --gres=gpu:1
#SBATCH --job-name=mpnn_rl_training
#SBATCH -c 3
#SBATCH --output=mpnn_rl.out
#SBATCH --account=weizg



path_to_PDB="./input_pdbs" # 输入的pdb
path_to_SCORE="/home/weizg/wei/work/TNFR/superbinder/score_file.json"  # 输入的score文件

output_dir="./proteinmpnn/outputs/mpnn_outputs"
if [ ! -d $output_dir ]
then
    mkdir -p $output_dir
fi

# 直接处理pdb，不生成中间文件。然后生成序列
/home/weizg/wei/miniconda3/envs/binder_mpnn/bin/python mpnn_rl_training.py \
        --pdb_path $path_to_PDB \
        --score_file_path $path_to_SCORE \
        --out_folder $output_dir \
        --path_to_model_weights "./proteinmpnn/vanilla_model_weights/" \
        --path_for_outputs_weights "./proteinmpnn/outputs/" \
        --model_name "v_48_020" \
        --num_seq_per_target 20 \
        --sampling_temp "0.1" \
        --sigma "0.05" \
        --seed 37 \
        --batch_size 1 \
        --n_steps 1000
