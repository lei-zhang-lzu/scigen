import os
from os.path import join
import sys
import json
import torch
from torch import nn

# Project root (independent of cwd)
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
_SCRIPT = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT not in sys.path:
    sys.path.insert(0, _SCRIPT)

from config_scigen import gnn_eval_path, home_dir, hydra_dir, job_dir, out_name, stab_pred_name_A, stab_pred_name_B, mag_pred_name
try:
    from config_scigen import thermo_pred_name
except ImportError:
    thermo_pred_name = ""
_gnn = gnn_eval_path if os.path.isabs(gnn_eval_path) else join(_ROOT, gnn_eval_path)
if _gnn not in sys.path:
    sys.path.append(_gnn)
from gnn_eval.utils.data import Dataset_Cls
from gnn_eval.utils.record import log_buffer, logger

from eval_funcs import load_model, load_model_mag, parse_arguments, process_data, load_df, classify_stability, generate_cif_files

torch.set_default_dtype(torch.float64)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
save_dir = os.path.join(home_dir, 'figures')

def main():
    args = parse_arguments(job_dir, out_name)
    model_names = [stab_pred_name_A, stab_pred_name_B]  # structural / generic stability GNNs
    if args.screen_thermo:
        if not thermo_pred_name:
            raise ValueError("screen_thermo=True 但 config_scigen.py 未设置 thermo_pred_name（先跑 gnn_eval/train_thermo.py）")
        model_names.append(thermo_pred_name)
    if args.screen_mag:
        model_names.append(mag_pred_name)
    jobdir = join(hydra_dir, args.job_dir)
    use_name = f"gen_{args.label}" if args.label else "gen"
    use_path = join(jobdir, f"eval_{use_name}.pt")
    tags = ["filtered"]
    if args.screen_thermo:
        tags.append("thermo")
    if args.screen_mag:
        tags.append("mag")
    folder_tag = "_".join(tags)
    loss_fn = nn.BCEWithLogitsLoss(reduce=False) 

    model_list = [{} for _ in range(len(model_names))]
    for i, model_name in enumerate(model_names):
        param_dict_path = join(gnn_eval_path, 'models', f'{model_name}_config.json')
        with open(param_dict_path, 'r') as f:
            param_dict = json.load(f)
        mag_model = False
        try:     
            model = load_model(model_name, param_dict, device, logger)
            # logger.info(f"Loaded model {model_name}.")
        except: 
            model = load_model_mag(model_name, param_dict, device, logger)
            mag_model = True
            # logger.info(f"Loaded model {model_name} for magnetic materials.")
        model_list[i]['model'] = model
        model_list[i]['param'] = {k: param_dict[k] for k in ['r_max', 'descriptor', 'scaler']}
        model_list[i]['param']['nearest'] = param_dict['nearest_neighbor']
        model_list[i]['param']['target'] = 'label' if mag_model else param_dict['target']
        model_list[i]['batch_size'] = param_dict['batch_size']

    # Process data
    astruct_list_full = process_data(use_path, logger)
    df = load_df(astruct_list_full, logger)
    
    # [1] Filter by SMACT validity
    df1 = df[df['smact_valid']].reset_index(drop=True)
    logger.info(f"[1] Filtered {len(df1)}/{len(df)} materials by SMACT validity.")
    
    # [2] Filter by space occupation ratio
    df2 = df1[df1['occupy_ratio'] < 1.7].reset_index(drop=True)
    logger.info(f"[2] Filtered {len(df2)}/{len(df1)} materials by space occupation ratio.")
    
    dfs = [df2]
    for i, model_dict in enumerate(model_list):
        model = model_dict['model']
        param_dict, batch_size = model_dict['param'], model_dict['batch_size']
        dataset = Dataset_Cls(dfs[-1], **param_dict)
        df = classify_stability(model, dataset, loss_fn, param_dict['scaler'], batch_size, device, logger)
        id_stable = df[df['pred'] == 1]['id'].values
        stage = "thermo" if model_names[i] == thermo_pred_name else (
            "mag" if args.screen_mag and model_names[i] == mag_pred_name else "stab"
        )
        logger.info(
            f"[{i+3}] [{stage}] Model {model_names[i]} classified "
            f"{len(id_stable)}/{len(dfs[-1])} materials as pass."
        )
        df_ = dfs[-1][dfs[-1]['mpid'].isin(id_stable)].reset_index(drop=True)
        dfs.append(df_)

    cif_dir= join(jobdir, use_name + '_' + folder_tag)
    if args.gen_cif:
        generate_cif_files(dfs[-1], cif_dir, logger)

    # Write logs from memory to the file
    log_file = join(cif_dir, f"{use_name}.log")
    logger.info(f"Save log to {log_file}: {len(dfs[-1])} materials.")
    with open(log_file, 'w') as f:
        f.write(log_buffer.getvalue())

if __name__ == "__main__":
    main()
