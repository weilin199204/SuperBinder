1.Introdution
    SuperBinder is a computational platform that integrates a reinforcement learning framework with ProteinMPNN to directly optimize minibinders for high-affinity binding.
2.Install
    (1) Download ProteinMPNN(https://github.com/dauparas/ProteinMPNN) and put it to proteinmpnn directory.
    (2) conda install -f env.yml
3.Run
    There is a expamle (Optimization for TNFR minibinder S1B2) in the 'examples' directory.for exapmle :'./input_pdb/'
    (1)The pdb files of designed minibinder and target (in a file, chain A must be minibinder) from ProteinMPNN show put into a empty folder.
    (2)The award function was controled by score_file.json. We read award functions based on the keywords in the dictionary. Set the score_file.json according your system.
    (3)The Prior model is set to the ProteinMPNN model.for example: model is in './proteinmpnn/vanilla_model_weights/', name is 'v_48_020.pt'
    (4)run the model to training:
    python mpnn_rl_training.py \
        --pdb_path ./input_pdb/ \
        --score_file_path score_file.json \
        --out_folder path_to_output_dir \
        --path_to_model_weights "./proteinmpnn/vanilla_model_weights/" \
        --path_for_outputs_weights "./proteinmpnn/outputs/" \
        --model_name "v_48_020" \
        --num_seq_per_target 20 \
        --sampling_temp "0.1" \
        --sigma "0.05" \
        --seed 37 \
        --batch_size 1 \
        --n_steps 1000
     "model_epoch_{step}.pt" will be generated in the directory.

     (5)run sampling:
        The minibinder can be designd by  ProteinMPNN use "model_epoch_{step}.pt".
    
4. Award Function
You can defined your award Function.
(1)The python files should put into "award funtion" dictionary. The funtion should be defined like this( for example: award_func):
def award_func(samples_seq, pdb, parameters,tmp_dir):
    ...
    return score

it read a single sequence and pdb, and then return the score for it.
(2)Add ("award_func":award_func) to the Dict SCORE_FUNCTIONS in FUNCTIONS.py