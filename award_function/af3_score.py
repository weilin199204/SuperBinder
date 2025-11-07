import subprocess
import os
import sys
import shutil
from pathlib import Path
import pandas as pd
import json
import csv
import numpy as np
from functools import partial
from collections import defaultdict

def get_interface_res_from_cif(cif_file, dist_cutoff=10):
    """Get interface residues from CIF file"""
    chain_coords = defaultdict(lambda: defaultdict(dict))

    with open(cif_file, 'r') as f:
        for line in f:
            if line.startswith('ATOM'):
                parts = line.split()
                atom_name = parts[3].strip()
                chain_id = parts[6]
                residue_id = int(parts[8])
                x = float(parts[10])
                y = float(parts[11])
                z = float(parts[12])

                if atom_name == "CA":
                    chain_coords[chain_id][residue_id] = np.array([x, y, z])

    chain_A_res = sorted(chain_coords["A"].keys())
    chain_B_res = sorted(list(set(res for chain, res_dict in chain_coords.items()
                               if chain != "A" for res in res_dict.keys())))

    chain_A_coords = np.array([chain_coords["A"][res] for res in chain_A_res])
    chain_B_coords = np.array([coords for chain, res_dict in chain_coords.items()
                              if chain != "A" for coords in res_dict.values()])

    dist = np.sqrt(np.sum((chain_A_coords[:, None, :] - chain_B_coords[None, :, :])**2, axis=2))
    interface_residues = np.where(dist < dist_cutoff)

    interface_A = sorted(set(chain_A_res[i] for i in interface_residues[0]))
    interface_B = sorted(set(chain_B_res[i] for i in interface_residues[1]))
    # print(f"interface_A: {interface_A}")
    # print(f"interface_B: {interface_B}")
    return interface_A, interface_B

def get_metrics_from_json(base_path, target, description):
    """Get all metric values for a specific description"""
    base_json_path = Path(base_path) / description / "seed-10_sample-0" #####delete target
    try:
        with open(base_json_path / "summary_confidences.json") as f:
            summary_data = json.load(f)
            complex_iptm = summary_data["iptm"]
            complex_ptm = summary_data["ptm"]
            monomer_ptm = summary_data["chain_ptm"][0]

        residue_atoms = defaultdict(list)
        chain_ca = defaultdict(dict)

        with open(base_json_path / "model.cif", 'r') as f:
            for line in f:
                if line.startswith('ATOM'):
                    parts = line.split()
                    residue_id = int(parts[8])
                    atom_name = parts[3].strip()
                    plddt = float(parts[14])
                    chain_id = parts[6]

                    if atom_name == "CA":
                        chain_ca[chain_id][residue_id] = plddt

        a_chain_ca_plddts = list(chain_ca["A"].values())
        monomer_ca_plddt = np.mean(a_chain_ca_plddts)

        all_ca_plddts = []
        for chain_plddts in chain_ca.values():
            all_ca_plddts.extend(chain_plddts.values())
        complex_ca_plddt = np.mean(all_ca_plddts)

        cif_file = base_json_path / "model.cif"
        interface_A, interface_B = get_interface_res_from_cif(cif_file)

        with open(base_json_path / "confidences.json") as f:
            conf_data = json.load(f)
            pae_matrix = np.array(conf_data["pae"])
            token_chain_ids = conf_data["token_chain_ids"]
            token_res_ids = conf_data["token_res_ids"]

            interface_A, interface_B = get_interface_res_from_cif(base_json_path / "model.cif")
            interface_A_indices = [i for i, (res_id, chain) in enumerate(zip(token_res_ids, token_chain_ids))
                                 if chain == "A" and res_id in interface_A]
            interface_B_indices = [i for i, (res_id, chain) in enumerate(zip(token_res_ids, token_chain_ids))
                                 if chain != "A" and res_id in interface_B]
            chain_A_indices = [i for i, chain in enumerate(token_chain_ids) if chain == "A"]
            chain_B_indices = [i for i, chain in enumerate(token_chain_ids) if chain != "A"]

 
            # ��~I�~E��~\�计��~W IPAE
            if interface_A_indices and interface_B_indices:
                ipae_ab = np.mean(pae_matrix[np.ix_(interface_A_indices, interface_B_indices)])
                ipae_ba = np.mean(pae_matrix[np.ix_(interface_B_indices, interface_A_indices)])
                ipae = np.mean([ipae_ab, ipae_ba])
            else:
                ipae = np.nan

            #ipae = np.mean([pae_matrix[np.ix_(interface_A_indices, interface_B_indices)], pae_matrix[np.ix_(interface_B_indices, interface_A_indices)]])
            monomer_pae = np.mean(pae_matrix[np.ix_(chain_A_indices, chain_A_indices)])
            pae_ab = np.mean(pae_matrix[np.ix_(chain_A_indices, chain_B_indices)])
            pae_ba = np.mean(pae_matrix[np.ix_(chain_B_indices, chain_A_indices)])
            pae_interaction = np.mean([pae_ab, pae_ba])

            #pae_interaction = np.mean([pae_matrix[np.ix_(chain_A_indices, chain_B_indices)], pae_matrix[np.ix_(chain_B_indices, chain_A_indices)]])
            complex_pae = np.mean(pae_matrix)

        return {
            "monomer_ca_plddt": monomer_ca_plddt,
            "monomer_pae": monomer_pae,
            "monomer_ptm": monomer_ptm,
            "complex_ca_plddt": complex_ca_plddt,
            "complex_pae": complex_pae,
            "complex_ptm": complex_ptm,
            "complex_iptm": complex_iptm,
            "pae_interaction": pae_interaction,
            "ipae": ipae
        }, None
    except Exception as e:
        return None, f"{target}/{description} - Error: {e}"
    
def process_row(base_path,pdb_name):
    target = ''
    description = pdb_name[:-4].strip()    
    metrics, error = get_metrics_from_json(base_path, target, description)
    return metrics


def af3_score(samples_seq, pdb, parameters,tmp_dir):
    # from pybel.ob import OBMolHydrogenize
    
    pythonpath = parameters['pythonpath']
    dbdir = parameters['dbdir']
    scriptpath = parameters['af3_score_home_dir']
    modeldir = parameters['af3_model_dir']
    weight = parameters['weights'] #list
    score_name = parameters['scores_name'] #list pae_interaction,complex_iptm,complex_ca_plddt
    sys.path.append(scriptpath+'/sample')
    #print(samples_seq, pdb)
    
    shutil.copy(pdb,tmp_dir+'af3_score_'+os.path.basename(pdb)[:-4]+'/pdb')
    current_path=Path.cwd()
    Path.chdir(tmp_dir+'af3_score_'+os.path.basename(pdb)[:-4])
    try:  
        extract_cmd=[pythonpath,
            scriptpath+'/test/1_extract_chains.py' ]
        subprocess.run(extract_cmd, check=True, capture_output=True)
        pdb2jax_cmd= [scriptpath+'/test/2_pdb2jax.py' ]
        subprocess.run(pythonpath,
                       pdb2jax_cmd, check=True, capture_output=True)   
        generate_json_cmd= [pythonpath,
                            scriptpath+'/test/3_generate_json.py']
        subprocess.run(generate_json_cmd, check=True, capture_output=True)   
        script_cmd=[pythonpath,
                    scriptpath+'/run_af3score.py',
                    '--db_dir='+dbdir,
                    '--model_dir='+modeldir,
                    '--json_path=./complex_json_files/'+os.path.basename(pdb)[:-4]+'.json',
                    '--path=./complex_h5/'+os.path.basename(pdb)[:-4]+'.h5',
                    '--output_dir=./score_results/',
                    '--run_data_pipeline=False',
                    '--run_inference=true',
                    '--init_guess=true', 
                    '--num_samples=1'                
]       
        subprocess.run(script_cmd, check=False, capture_output=True)        
        metrics=process_row('./score_results',os.path.basename(pdb))

        score =0.0
        if metrics is not None:
            for i in range(len(score_name)):
                if score_name[i] == 'pae_interaction':
                    if metrics[score_name[i]] <= 10:
                        tmp_score =  10.0
                    else :
                        tmp_score =  0.0
                    score=score+tmp_score* weight[i]
                elif score_name[i] == 'complex_ca_plddt':
                    score=score+metrics[score_name[i]]/ 10.0 * weight[i]
                elif score_name[i] == 'complex_iptm':
                    score=score+metrics[score_name[i]]*weight[i]*10.0
    except:
            score=0.00
    Path.chdir(tmp_dir) 
    shutil.rmtree('af3_score_'+os.path.basename(pdb)[:-4]) 
    Path.chdir(current_path)     
    return score

