import subprocess
import os
from pathlib import Path
import shutil
def proaffinity(samples_seq, pdb, parameters,tmp_dir):
    # from pybel.ob import OBMolHydrogenize
    
    pythonpath = parameters['pythonpath']
    adtpath = parameters['adtpath']
    scriptpath = parameters['scriptpath']
    chainid = parameters['target_chainid']
    weight = parameters['weight']   
    #print(samples_seq, pdb)
    current_path=Path.cwd()
    Path.chdir(tmp_dir) 
    os.mkdir(os.path.basename(pdb)[:-4]+'affinity') 
    Path.chdir(os.path.basename(pdb)[:-4]+'affinity') 
    receptor_cmd=[
            adtpath+'/bin/pythonsh',
            adtpath+'/MGLToolsPckgs/AutoDockTools/Utilities24/prepare_receptor4.py',
            '-r ', pdb,
            '-o', os.path.basename(pdb)+'qt']
    subprocess.run(receptor_cmd, check=True, capture_output=True)
    script_cmd=[pythonpath,
                scriptpath,
                '-f',
                os.path.basename(pdb)+'qt',
                '-c', 
                str(chainid+',A')]   
    subprocess.run(script_cmd, check=False, capture_output=True)
    
    try:
            f = open('result_' + os.path.basename(pdb) + "qt.txt")
            score=float(f.readline().split(' ')[2])*weight
            print(score)
            f.close()
            #os.remove('result_' + os.path.basename(pdb) + "qt.txt")
            #os.remove(os.path.basename(pdb) + 'qt')
    except:
            score=0.00
    Path.chdir(tmp_dir) 
    shutil.rmtree(os.path.basename(pdb)[:-4]+'affinity')
    Path.chdir(current_path)        
    return score

