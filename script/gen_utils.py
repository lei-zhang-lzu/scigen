import torch
from tqdm import tqdm
from torch_geometric.data import Data
from torch.utils.data import Dataset
import numpy as np
import random   
import pickle as pkl
from sc_utils import *  
from sc_natm import natm_dist


# reference of metallic radii: https://www.sciencedirect.com/science/article/pii/0022190273803574
metallic_radius = {'Mn': 1.292, 'Fe': 1.277, 'Co': 1.250, 'Ni': 1.246, 'Ru': 1.339, 'Nd': 1.821, 'Gd': 1.802, 'Tb': 1.781, 'Dy': 1.773, 'Yb': 1.940}
with open('./data/kde_bond.pkl', 'rb') as file:
    kde_dict = pkl.load(file)

def convert_seconds_short(sec):
    minutes, seconds = divmod(int(sec), 60)
    hours, minutes = divmod(minutes, 60)
    days, hours = divmod(hours, 24)
    return f"{days:02d}:{hours:02d}:{minutes:02d}:{seconds:02d}"

# I am trying to pass None keyword as a command line parameter to a script as follows, if I explicity mention Category=None it works but the moment I switch to sys.argv[1] it fails, any pointers on how to fix this? Please wriite a function that takes a list of strings and returns a dictionary with the key as the first letter of the string and the value as the string itself. If the first letter is already a key, add the string to the list of values.
def parse_none_or_value(argument, obj=float):
    if argument == 'None':
        return None
    return obj(argument)

def composition_site_symbols(
    formula: str,
    type_known: str,
    num_known: int,
    num_atom: int,
) -> list[str]:
    """把化学式展开成位点元素列表：前 num_known 个钉 type_known，其余按剩余组成填充。"""
    from pymatgen.core import Composition

    counts = {
        el: int(round(amt))
        for el, amt in Composition(formula).as_dict().items()
        if int(round(amt)) > 0
    }
    total = sum(counts.values())
    if total <= 0:
        raise ValueError(f"无法从化学式「{formula}」得到原子")
    if total != num_atom:
        if num_atom % total == 0:
            k = num_atom // total
            counts = {el: n * k for el, n in counts.items()}
        else:
            raise ValueError(
                f"化学式「{formula}」有 {total} 个原子，与 num_atom={num_atom} 不一致"
            )
    if counts.get(type_known, 0) < num_known:
        raise ValueError(
            f"化学式「{formula}」中 {type_known} 不足 {num_known} 个，无法钉在约束位点"
        )
    rest_counts = dict(counts)
    rest_counts[type_known] = rest_counts[type_known] - num_known
    rest: list[str] = []
    for el, n in rest_counts.items():
        rest.extend([el] * n)
    random.shuffle(rest)
    out = [type_known] * num_known + rest
    if len(out) != num_atom:
        raise ValueError("组成展开后原子数不匹配")
    missing = [s for s in out if s not in chemical_symbols]
    if missing:
        raise ValueError(f"不支持的元素：{', '.join(sorted(set(missing)))}")
    return out


def _formula_natoms(formula: str) -> int:
    from pymatgen.core import Composition

    counts = Composition(formula).as_dict()
    n = sum(int(round(amt)) for amt in counts.values())
    if n <= 0:
        raise ValueError(f"无法从化学式「{formula}」得到原子数")
    return n


class SampleDataset(Dataset):      
    def __init__(self, dataset, 
                 natm_range, 
                 total_num, 
                 bond_sigma_per_mu, 
                 use_min_bond_len, 
                 known_species, 
                 sc_list, 
                 frac_z,
                 c_vec_cons, 
                 reduced_mask, 
                 seed, 
                 device,
                 composition=None,
                 pin_atom_types=False,
                 bond_species=None):
        super().__init__()
        self.seed = seed
        set_seeds(self.seed)
        self.dataset = dataset
        self.natm_range = sorted([int(i) for i in natm_range])
        self.natm_min, self.natm_max = self.natm_range[0], self.natm_range[-1]
        print('natm_range: ', [self.natm_min, self.natm_max])
        self.total_num = total_num 
        self.bond_sigma_per_mu = bond_sigma_per_mu
        self.use_min_bond_len = use_min_bond_len
        self.known_species = known_species   
        self.sc_options = sc_list   
        self.sc_list = random.choices(self.sc_options, k=self.total_num)  
        self.frac_z = frac_z
        self.c_vec_cons = c_vec_cons
        self.reduced_mask = reduced_mask
        self.device = device
        self.composition = (composition or "").strip() or None
        self.pin_atom_types = bool(pin_atom_types)
        self.bond_species = (bond_species or "").strip() or None
        self.comp_natoms = _formula_natoms(self.composition) if self.composition else None
        self.comp_has_oxygen = False
        if self.composition:
            from pymatgen.core import Composition as _C

            self.comp_has_oxygen = "O" in _C(self.composition).as_dict()
        self.num_atom_distribution()
        self.process()
        self.generate_dataset()   
        
    def get_num_atoms(self):
        self.num_atom_list = []
        for (n_kn, sc) in zip(self.num_known_list, self.sc_list):    
            type_distribution = self.distributions_dict[sc].copy()
            # Set the first n elements to 0
            type_distribution[:n_kn+1] = [0] * (n_kn + 1)
            type_distribution[:self.natm_min] = [0] * self.natm_min
            sum_p = sum(type_distribution)
            assert sum_p > 0.0, f"sum_p is {sum_p}, type_distribution: {type_distribution}"
            type_distribution_norm = [p / sum_p for p in type_distribution] 
            num_atom = np.random.choice(len(type_distribution_norm), 1, p = type_distribution_norm)[0]
            self.num_atom_list.append(num_atom)


    def num_atom_distribution(self):
        if self.dataset == 'uniform':  
            self.distributions_dict = {sc: natm_dist[self.dataset][:self.natm_max+1] for sc in self.sc_options} 
        else:
            self.distributions_dict = {sc: (natm_dist[sc][:self.natm_max+1] if sc in natm_dist.keys() 
                                            else natm_dist[self.dataset][:self.natm_max+1]) for sc in self.sc_options}

    def process(self):
        self.type_known_list = random.choices(self.known_species, k=self.total_num)
        # self.num_known_list =[num_known_dict[sc] for sc in self.sc_list]
        if self.bond_sigma_per_mu is not None:  
            # print('Sample bond length from Gaussian')
            self.radii_list = [metallic_radius[s] for s in self.type_known_list]
            self.bond_mu_list = [2*r for r in self.radii_list]
            self.bond_sigma_list = [b*self.bond_sigma_per_mu for b in self.bond_mu_list]
            self.bond_len_list = [np.random.normal(self.bond_mu_list[i], self.bond_sigma_list[i]) for i in range(self.total_num)]
        else:
            # print('Sample bond length from KDE')
            self.min_bond_len_dict = {elem: 0 for elem in chemical_symbols}
            if self.use_min_bond_len:
                for k, v in metallic_radius.items():
                    self.min_bond_len_dict[k] = 2*v
            bond_keys = [self.bond_species or s for s in self.type_known_list]
            oxide_bond = (self.bond_species == "O") or self.comp_has_oxygen
            self.bond_len_list = []
            for s in bond_keys:
                if s not in kde_dict:
                    raise ValueError(f"键长 KDE 不支持元素「{s}」")
                bl = float(kde_dict[s].resample(1).item())
                if oxide_bond:
                    bl = min(max(bl, 1.60), 2.60)
                else:
                    bl = max(bl, self.min_bond_len_dict.get(s, 0))
                self.bond_len_list.append(bl)
        self.frac_z_known_list = [random.uniform(0, 1) for _ in range(self.total_num)]
        self.is_carbon = self.dataset == 'carbon_24' 

        self.num_known_list = []
        self.num_atom_list = []
        self.frac_coords_list = []
        self.atom_types_list = []
        self.lattice_list = []
        self.mask_x_list, self.mask_t_list, self.mask_l_list =  [], [], [] 
        # self.get_num_atoms()
        for i, (sc, type_known, bond_len, frac_z_known) in enumerate(zip(self.sc_list, self.type_known_list, self.bond_len_list, self.frac_z_known_list)):
            sc_obj = sc_dict[sc] 
            sc_material = sc_obj(bond_len=bond_len, 
                              num_atom=None, 
                              type_known=type_known, 
                              frac_z=frac_z_known, 
                              c_vec_cons=self.c_vec_cons, 
                              reduced_mask=self.reduced_mask, 
                              device=self.device)    
            num_known = sc_material.num_known
            if self.comp_natoms is not None:
                num_atom = int(self.comp_natoms)
                if num_atom <= num_known:
                    raise ValueError(
                        f"化学式原子数 {num_atom} 不能少于约束位点数 {num_known}"
                    )
            else:
                type_distribution = self.distributions_dict[sc].copy()
                type_distribution[:num_known+1] = [0] * (num_known + 1)
                type_distribution[:self.natm_min] = [0] * self.natm_min
                sum_p = sum(type_distribution)
                assert sum_p > 0.0, f"sum_p is {sum_p}, type_distribution: {type_distribution}"
                type_distribution_norm = [p / sum_p for p in type_distribution]
                num_atom = np.random.choice(len(type_distribution_norm), 1, p=type_distribution_norm)[0]
            sc_material.num_atom = num_atom
            sc_material.frac_coords_all()
            sc_material.atm_types_all()
            if self.composition:
                symbols = composition_site_symbols(
                    self.composition, type_known, num_known, num_atom
                )
                types_idx = [chemical_symbols.index(s) for s in symbols]
                sc_material.atom_types = torch.tensor(types_idx)
                if self.pin_atom_types:
                    sc_material.mask_t = torch.ones_like(sc_material.mask_t)

            self.num_known_list.append(num_known)
            self.num_atom_list.append(num_atom)
            self.frac_coords_list.append(sc_material.frac_coords)
            self.atom_types_list.append(sc_material.atom_types)
            self.lattice_list.append(sc_material.cell)
            self.mask_x_list.append(sc_material.mask_x)
            self.mask_t_list.append(sc_material.mask_t)
            self.mask_l_list.append(sc_material.mask_l)
            
    def generate_dataset(self):
        self.data_list = []
        for index in tqdm(range(self.total_num)):
            num_atom = np.round(self.num_atom_list[index]).astype(np.int64)
            num_known_ = np.round(self.num_known_list[index]).astype(np.int64)
            frac_coords_known_=self.frac_coords_list[index]
            lattice_known_=self.lattice_list[index].unsqueeze(0)
            atom_types_known_=self.atom_types_list[index]
            mask_x_, mask_l_, mask_t_ = [a[index] for a in [self.mask_x_list, self.mask_l_list, self.mask_t_list]]
            
            data = Data(
                num_atoms=torch.LongTensor([num_atom]),
                num_nodes=num_atom,
                num_known=num_known_,    
                frac_coords_known=frac_coords_known_,    
                lattice_known=lattice_known_,    
                atom_types_known=atom_types_known_,    
                mask_x=mask_x_,    
                mask_l=mask_l_,    
                mask_t=mask_t_,    
                
            )
            if self.is_carbon:
                data.atom_types = torch.LongTensor([6] * num_atom)
            self.data_list.append(data) 


    def __len__(self):
        return self.total_num

    def __getitem__(self, index):
        return self.data_list[index]
    
def set_seeds(seed) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)