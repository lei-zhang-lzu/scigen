#%%
"""Train a thermodynamic GNN classifier (Ehull / formation energy).

Binary label: energy_col < threshold  →  1 (likely thermodynamically plausible).
Use the saved ``thermo_<timestamp>.torch`` with ``script/eval_screen.py --screen_thermo True``.
"""
import argparse
import json
import os
import pickle as pkl
import time
from os.path import join

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch_geometric.loader import DataLoader

from utils.common import make_dict
from utils.data import Dataset_Cls
from utils.model_class import GraphNetworkClassifier
from utils.model_train import train_classifier
from utils.output import generate_dataframe
from utils.plot_data import plot_confusion_matrices
from utils.record import log_buffer, logger

from config_eval import matbench_data_dir, model_dir, data_dir, seedn

torch.set_default_dtype(torch.float64)
device = "cuda" if torch.cuda.is_available() else "cpu"
file_name = os.path.basename(__file__)


def parse_args():
    p = argparse.ArgumentParser(description="Train thermodynamic GNN filter (ehull / formation energy)")
    p.add_argument("--target", default="ehull", choices=["ehull", "f_energy"], help="Energy column used as thermo proxy")
    p.add_argument("--threshold", default=0.1, type=float, help="Pass if energy_col < threshold (eV/atom)")
    p.add_argument("--save-file", default=None, help="Pickle of MP/WBM table (default: data_dir/mbd_mp.pkl)")
    p.add_argument("--max-iter", default=150, type=int)
    p.add_argument("--batch-size", default=16, type=int)
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--load-saved-data", type=lambda x: str(x).lower() == "true", default=True)
    return p.parse_args()


def maybe_wandb(enabled, run_name, target, conf_dict, model):
    try:
        import wandb
    except ImportError:
        if enabled:
            logger.info("wandb not installed; logging skipped")
        return None
    mode = "online" if enabled else "disabled"
    wandb.init(project="gnn_eval", name=f"{run_name}_{target}", mode=mode)
    if enabled:
        wandb.config.update(conf_dict)
        wandb.watch(model, log="all")
    return wandb


def main():
    args = parse_args()
    r_max = 4
    tr_ratio = 0.9
    nearest_neighbor = False
    descriptor = "ie"
    scaler = None
    k_fold = 5
    lmax, mul, nlayers = 2, 8, 1
    number_of_basis, radial_layers, radial_neurons = 10, 1, 100
    node_dim = node_embed_dim = input_dim = 118
    input_embed_dim = 32
    out_dim = 64
    irreps_out = f"{out_dim}x0e"
    loss_fn = nn.BCEWithLogitsLoss(reduce=False)
    lr, weight_decay, schedule_gamma = 0.005, 0.05, 0.96

    save_file = args.save_file or join(data_dir, "mbd_mp.pkl")
    run_name = "thermo_" + time.strftime("%y%m%d-%H%M%S", time.localtime())
    os.makedirs(model_dir, exist_ok=True)

    conf_dict = make_dict(
        [
            file_name,
            run_name,
            model_dir,
            data_dir,
            r_max,
            tr_ratio,
            nearest_neighbor,
            args.batch_size,
            scaler,
            args.target,
            descriptor,
            save_file,
            args.threshold,
            args.max_iter,
            k_fold,
            lmax,
            mul,
            nlayers,
            number_of_basis,
            radial_layers,
            radial_neurons,
            node_dim,
            node_embed_dim,
            input_dim,
            input_embed_dim,
            out_dim,
            irreps_out,
            loss_fn.__class__.__name__,
            lr,
            weight_decay,
            schedule_gamma,
            seedn,
        ]
    )
    conf_dict["filter_type"] = "thermo"
    conf_dict["stable_threshold"] = args.threshold
    conf_dict["target"] = args.target
    conf_dict["batch_size"] = args.batch_size
    conf_dict["r_max"] = r_max
    conf_dict["descriptor"] = descriptor
    conf_dict["scaler"] = scaler
    conf_dict["nearest_neighbor"] = nearest_neighbor
    conf_dict["mul"] = mul
    conf_dict["irreps_out"] = irreps_out
    conf_dict["lmax"] = lmax
    conf_dict["nlayers"] = nlayers
    conf_dict["number_of_basis"] = number_of_basis
    conf_dict["radial_layers"] = radial_layers
    conf_dict["radial_neurons"] = radial_neurons
    conf_dict["node_dim"] = node_dim
    conf_dict["node_embed_dim"] = node_embed_dim
    conf_dict["input_dim"] = input_dim
    conf_dict["input_embed_dim"] = input_embed_dim

    logger.info("Thermodynamic GNN training")
    for k, v in conf_dict.items():
        logger.info(f"{k}: {v}")

    if args.load_saved_data and os.path.isfile(save_file):
        data = pd.read_pickle(save_file)
        logger.info(f"Loaded data from {save_file}")
    else:
        from pymatgen.entries.computed_entries import ComputedStructureEntry
        from pymatgen.io.ase import AseAtomsAdaptor
        from ase import Atoms

        mbd_mp_path = join(matbench_data_dir, "mp")
        data_path = join(mbd_mp_path, "2023-02-07-mp-computed-structure-entries.json.gz")
        df_mp = pd.read_json(data_path)
        mp_summary_path = join(mbd_mp_path, "2023-01-10-mp-energies.csv.gz")
        df_mp_summary = pd.read_csv(mp_summary_path, na_filter=False)
        df_mp["structure"] = df_mp["entry"].map(
            lambda x: Atoms(AseAtomsAdaptor().get_atoms(ComputedStructureEntry.from_dict(x).structure))
        )
        df_mp["ehull"] = df_mp["material_id"].map(
            lambda x: df_mp_summary[df_mp_summary["material_id"] == x]["energy_above_hull"].item()
        )
        df_mp.rename(columns={"material_id": "mpid"}, inplace=True)
        data = df_mp
        with open(save_file, "wb") as file:
            pkl.dump(data, file)
        logger.info(f"Saved processed MP table to {save_file}")

    if args.target not in data.columns:
        raise KeyError(f"Column {args.target!r} missing. Available: {list(data.columns)}")

    data["stable"] = np.where(data[args.target] < args.threshold, 1, 0)
    data["label"] = data["stable"]
    if "ehull" not in data.columns:
        data["ehull"] = data[args.target]
    logger.info(f"Data loaded: {len(data)}")
    logger.info(f"Thermo-pass (< {args.threshold} eV): {int(data['stable'].sum())} / {len(data)}")

    dataset = Dataset_Cls(data, r_max, "ehull", descriptor, scaler, nearest_neighbor)
    num = len(dataset)
    tr_nums = [int((num * tr_ratio) // k_fold)] * k_fold
    te_num = num - sum(tr_nums)
    idx_tr, idx_te = train_test_split(range(num), test_size=te_num, random_state=seedn)
    tr_set, te_set = torch.utils.data.Subset(dataset, idx_tr), torch.utils.data.Subset(dataset, idx_te)
    np.savetxt(join(model_dir, f"{run_name}_idx_tr.txt"), idx_tr, fmt="%d")
    np.savetxt(join(model_dir, f"{run_name}_idx_te.txt"), idx_te, fmt="%d")
    logger.info(f"Split: {len(tr_set)} train / {len(te_set)} test")

    model = GraphNetworkClassifier(
        mul,
        irreps_out,
        lmax,
        nlayers,
        number_of_basis,
        radial_layers,
        radial_neurons,
        node_dim,
        node_embed_dim,
        input_dim,
        input_embed_dim,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=schedule_gamma)

    wb = maybe_wandb(not args.no_wandb, run_name, args.target, conf_dict, model)
    with open(join(model_dir, f"{run_name}_config.json"), "w") as f:
        json.dump(conf_dict, f, default=str)
    logger.info(f"Config saved: {run_name}_config.json")

    train_classifier(
        model,
        optimizer,
        tr_set,
        tr_nums,
        te_set,
        loss_fn,
        run_name,
        args.max_iter,
        k_fold,
        scheduler,
        device,
        args.batch_size,
    )
    logger.info(f"Finished training {run_name}")

    model = model.eval()
    df_tr = generate_dataframe(model, DataLoader(tr_set, batch_size=args.batch_size), loss_fn, scaler, device)
    df_te = generate_dataframe(model, DataLoader(te_set, batch_size=args.batch_size), loss_fn, scaler, device)
    fig = plot_confusion_matrices(
        {"train": df_tr, "test": df_te}, run_name, save_path=join(model_dir, run_name + "_cm_subplot.png")
    )
    if wb is not None and getattr(wb, "run", None) is not None and wb.run.mode != "disabled":
        wb.log({"confusion_matrix_final": wb.Image(fig)})
        wb.finish()
    elif wb is not None:
        wb.finish()

    with open(join(model_dir, f"{run_name}.log"), "w") as f:
        f.write(log_buffer.getvalue())
    print(f"Thermodynamic GNN saved as {join(model_dir, run_name)}.torch")
    print(f"Set thermo_pred_name = \"{run_name}\" in config_scigen.py")
    print("Then: python script/eval_screen.py --label <out_name> --screen_thermo True")


if __name__ == "__main__":
    main()
