import subprocess
import os
import shutil
from pathlib import Path
def deeptm(samples_seq, pdb, parameters,tmp_dir):
    # from pybel.ob import OBMolHydrogenize
    
    spd3pythonpath = parameters['spd3_pythonpath']
    deeptmpythonpath = parameters['deeptm_pythonpath']
    sp3scriptpath = parameters['spd3_scriptpath']
    blastpath = parameters['psiblast_path']
    hhblistpath= parameters['hhblits_path']
    deeptmpath= parameters['deeptm_path']
    unif90path= parameters['unif90_path']
    unif30path=parameters['unif30_path']
    weight = parameters['weight']
    current_path=Path.cwd()
    Path.chdir(tmp_dir)
    os.mkdir(os.path.basename(pdb)[:-4]+'deeptm')
    Path.chdir(tmp_dir+os.path.basename(pdb)[:-4]+'deeptm')
    os.mkdir('Data')
    Path.chdir('Data')
    os.mkdir('edge_features_OGT')
    os.mkdir('edge_features_Tm')
    os.mkdir('node_features_Tm')
    os.mkdir('fasta')
    os.mkdir('pssm')
    os.mkdir('spd33')
    os.mkdir('PSSM_HHM_A3M')
    os.mkdir('PSSM_HHM_A3M/hhm')
    os.symlink(deeptmpath+'/Data/oneD_mean_Tm.npy','oneD_mean_Tm.npy')
    os.symlink(deeptmpath+'/Data/aa_phy7','aa_phy7')
    os.symlink(deeptmpath+'/Data/BLOSUM62_dim23.txt','BLOSUM62_dim23.txt')
    os.symlink(deeptmpath+'/oneD_std_Tm.npy','oneD_std_Tm.npy')
    Path.chdir(tmp_dir+os.path.basename(pdb)[:-4]+'deeptm')
    fasta=open('input.fasta','w')
    fasta.write(">a")
    fasta.write(samples_seq)
    fasta.close()
    
    try:
        f=open('input.csv','w')  
        f.write('uniprot_id,tm,ogt,ph,sequence')        
        psiblast_cmd=[
                blastpath,
                '-db',
                unif90path+'/uniref90',
                '-query',
                'input.fasta',
                '-out_ascii_pssm',
                'input.pssm',
                '-evalue',
                '0.001', 
                '-num_iterations',
                '3',
                '-num_threads',
                '1' ]
        subprocess.run(psiblast_cmd, check=True, capture_output=True)

        hhblits_cmd=[hhblistpath,
                    '-i',
                    'input.fasta',
                    '-d',
                    unif30path+'/UniRef30_2023_02',
                    '-n',
                    '3',
                    '-ohhm',
                    'input.hhm',
                    '-cpu',
                    '1'
                    ]   
        subprocess.run(hhblits_cmd, check=False, capture_output=True)
        os.symlink('input.pssm','Data/pssm/input.pssm')
        os.symlink('input.hhm','Data/PSSM_HHM_A3M/hhm/input.hhm')
        os.symlink('input.fasta','input.seq')
        spider3_cmd=[spd3pythonpath,
                     sp3scriptpath+'/script/spider3_pred.py',
                     'input.seq'
        ]
        subprocess.run(spider3_cmd, check=False, capture_output=True)
        os.symlink('input.spd33','Data/spd33/input.spd33')
        os.symlink('input.fasta','Data/fasta/input')
        f.write('input,60,60,7,'+samples_seq)
        f.close()
        listf=open('input.list','w')
        listf.write('input')
        listf.close()
        get_1d_cmd=[deeptmpythonpath,
                    deeptmpath+'/get1D_features_Tm.py',
                    'input.list'
        ]
        subprocess.run(get_1d_cmd, check=False, capture_output=True)
        get_2d_cmd=[deeptmpythonpath,
                    deeptmpath+'/get2D_features_Tm.py',
                    'input.list'
        ]
        subprocess.run(get_2d_cmd, check=False, capture_output=True)
        pred_cmd=[deeptmpythonpath,
                    deeptmpath+'/pred_Tm.py',
                    'input.list'
        ]
        subprocess.run(get_1d_cmd, check=False, capture_output=True)               
        f = open('Fold4_best_model.pklinput.list_detail.csv')
        f.readline()
        score=float(f.readline().split(',')[-1])/100.0 *weight
        f.close()
    except:
            score=0.5 *weight
    Path.chdir(tmp_dir) 
    shutil.rmtree(os.path.basename(pdb)[:-4]+'deeptm')
    Path.chdir(current_path)      
    return score

