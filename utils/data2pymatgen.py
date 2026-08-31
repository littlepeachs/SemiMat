
import lmdb
import torch
from pymatgen.core.structure import Structure
from pymatgen.core.lattice import Lattice
from pymatgen.core.periodic_table import Element
from torch_geometric.data import Data
periodic_table = {
    1: "H", 2: "He", 3: "Li", 4: "Be", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 10: "Ne",
    11: "Na", 12: "Mg", 13: "Al", 14: "Si", 15: "P", 16: "S", 17: "Cl", 18: "Ar", 19: "K", 20: "Ca",
    21: "Sc", 22: "Ti", 23: "V", 24: "Cr", 25: "Mn", 26: "Fe", 27: "Co", 28: "Ni", 29: "Cu", 30: "Zn",
    31: "Ga", 32: "Ge", 33: "As", 34: "Se", 35: "Br", 36: "Kr", 37: "Rb", 38: "Sr", 39: "Y", 40: "Zr",
    41: "Nb", 42: "Mo", 43: "Tc", 44: "Ru", 45: "Rh", 46: "Pd", 47: "Ag", 48: "Cd", 49: "In", 50: "Sn",
    51: "Sb", 52: "Te", 53: "I", 54: "Xe", 55: "Cs", 56: "Ba", 57: "La", 58: "Ce", 59: "Pr", 60: "Nd",
    61: "Pm", 62: "Sm", 63: "Eu", 64: "Gd", 65: "Tb", 66: "Dy", 67: "Ho", 68: "Er", 69: "Tm", 70: "Yb",
    71: "Lu", 72: "Hf", 73: "Ta", 74: "W", 75: "Re", 76: "Os", 77: "Ir", 78: "Pt", 79: "Au", 80: "Hg",
    81: "Tl", 82: "Pb", 83: "Bi", 84: "Po", 85: "At", 86: "Rn", 87: "Fr", 88: "Ra", 89: "Ac", 90: "Th",
    91: "Pa", 92: "U", 93: "Np", 94: "Pu", 95: "Am", 96: "Cm", 97: "Bk", 98: "Cf", 99: "Es", 100: "Fm",
    101: "Md", 102: "No", 103: "Lr", 104: "Rf", 105: "Db", 106: "Sg", 107: "Bh", 108: "Hs", 109: "Mt",
    110: "Ds", 111: "Rg", 112: "Cn", 113: "Nh", 114: "Fl", 115: "Mc", 116: "Lv", 117: "Ts", 118: "Og"
}

periodic_table_reverse = {v: k for k, v in periodic_table.items()}

def torch_geometric_to_pymatgen(data):
    """
    Convert a PyTorch Geometric Data object to a pymatgen Structure object.
    
    Args:
        data (torch_geometric.data.Data): Data object containing crystal structure information.
    
    Returns:
        pymatgen.core.structure.Structure: The converted Structure object.
    """
    # Extract atomic coordinates (usually stored in data.pos)
    coords = data.pos.numpy()  # Convert to numpy array
    
    # Extract atomic species (usually stored in data.x or data.z)
    if hasattr(data, 'atomic_numbers'):
        # If atomic numbers are available
        atomic_numbers = data.atomic_numbers.numpy()
        species = [periodic_table[z] for z in atomic_numbers]

    # Extract lattice parameters (usually need to be stored manually in the Data object)
    if hasattr(data, 'cell'):
        # If lattice parameters are stored as a 3x3 matrix
        lattice_matrix = data.cell.numpy().squeeze(0)
    
    # Create lattice object
    lattice = Lattice(lattice_matrix)
    # Create Structure object

    structure = Structure(lattice=lattice,species=species,coords=coords,coords_are_cartesian=True)
    
    return structure

def pymatgen_to_torch_geometric(structure: Structure) -> Data:
    """
    Convert a pymatgen Structure object to a torch_geometric Data object.

    Args:
        structure (pymatgen.core.structure.Structure): Pymatgen structure object.

    Returns:
        torch_geometric.data.Data: Data object containing structure information.
    """

    
    pos = torch.tensor(structure.cart_coords, dtype=torch.float)


    atomic_numbers = torch.tensor(structure.atomic_numbers, dtype=torch.long)


    cell = torch.tensor(structure.lattice.matrix, dtype=torch.float).unsqueeze(0)
    fix = torch.zeros_like(atomic_numbers)
    natoms = torch.tensor(len(atomic_numbers), dtype=torch.long)


    data = Data(pos=pos, atomic_numbers=atomic_numbers, cell=cell, fix=fix, natoms=natoms)
    
    return data
