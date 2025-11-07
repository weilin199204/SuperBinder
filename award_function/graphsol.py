import subprocess
import os
import shutil
from pathlib import Path
def graphsol(samples_seq, pdb, parameters,tmp_dir):
    # from pybel.ob import OBMolHydrogenize
    
    spd3pythonpath = parameters['spd3_pythonpath']
    #deeptmpythonpath = parameters['deeptm_pythonpath']
    sp3scriptpath = parameters['spd3_scriptpath']
    blastpath = parameters['psiblast_path']
    hhblistpath= parameters['hhblits_path']
    pydca_pythonpath= parameters['pydca_pythonpath']
    pydcat_path = parameters['pydcat_path']
    #deeptmpath= parameters['deeptm_path']
    ccmpred_path=parameters['ccmpred_path']
    spot_contact_pythonpath=parameters['spot_contact_pythonpath']
    spot_contact_path=parameters['spot_contact_path']
    graphsol_pythonpath=parameters['graphsol_pythonpath']
    graphsol_path=parameters['graphsol_path']
    unif90path= parameters['unif90_path']
    unif30path=parameters['unif30_path']
    weight = parameters['weight']
    current_path=Path.cwd()
    Path.chdir(tmp_dir)
    os.mkdir(os.path.basename(pdb)[:-4]+'graphsol')
    Path.chdir(tmp_dir+os.path.basename(pdb)[:-4]+'graphsol')
    os.mkdir('Data')
    Path.chdir('Data')
    os.mkdir('source')
    Path.chdir('source')

    fasta=open('input.fasta','w')
    fasta.write(">input")
    fasta.write(samples_seq)
    fasta.close()
    shutil.copyfile("input.fasta","input")
    inputf=open('input.txt','w')
    inputf.write("input")
    inputf.close()
    try:
        #f=open('input.csv','w')  
        #f.write('uniprot_id,tm,ogt,ph,sequence')        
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
                    '-oa3m',
                    'input.a3m', 
                    '-o',
                    'input.hhr',
                    '-cpu',
                    '1'
                    ]   
        subprocess.run(hhblits_cmd, check=False, capture_output=True)
        #os.symlink('input.pssm','Data/pssm/input.pssm')
        #os.symlink('input.hhm','Data/PSSM_HHM_A3M/hhm/input.hhm')
        #os.symlink('input.fasta','input.seq')
        spider3_cmd=[spd3pythonpath,
                     sp3scriptpath+'/script/spider3_pred.py',
                     'input.seq'
        ]
        subprocess.run(spider3_cmd, check=False, capture_output=True)
        #os.symlink('input.spd33','Data/spd33/input.spd33')
        #os.symlink('input.fasta','Data/fasta/input')
        #f.write('input,60,60,7,'+samples_seq)
        #f.close()
        #listf=open('input.list','w')
        #listf.write('input')
        #listf.close()
        pydca_cmd=[pydca_pythonpath,
                   pydcat_path+'/test/dca-test.py',
                   'input.a3m',
                   'input.di'
        ]
        subprocess.run(pydca_cmd, check=False, capture_output=True)

        ccmpred_cmd= [ccmpred_path,
                     '-d',
                     os.environ["CUDA_VISIBLE_DEVICES"],
                     '-i',
                     'input.a3m',
                     '-o',
                     'input.mat'             
        ]
        subprocess.run(ccmpred_cmd, check=False, capture_output=True)

        spot_contact_cmd=[spot_contact_pythonpath,
                          spot_contact_path+'/scripts/run_all_models.py',
                          '--input_list',
                          'input.txt',
                          '--gpu',
                          os.environ["CUDA_VISIBLE_DEVICES"]]

        subprocess.run(spot_contact_cmd, check=False, capture_output=True)
        Path.chdir(tmp_dir+os.path.basename(pdb)[:-4]+'graphsol')

        graphsol_cmd=[graphsol_pythonpath,
                      graphsol_path+'/predict.py',
                      ]
        subprocess.run(graphsol_cmd, check=False, capture_output=True)

        f = open('./Result/result.csv')
        f.readline()
        score=float(f.readline().split(',')[1])*10*weight
        f.close()
    except:
            score=5.00
    Path.chdir(tmp_dir) 
    shutil.rmtree(os.path.basename(pdb)[:-4]+'graphsol')
    Path.chdir(current_path)      
    return score

