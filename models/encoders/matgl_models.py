import torch
import torch.nn as nn
import dgl
import numpy as np
from matgl.models import M3GNet
from matgl.ext.pymatgen import Structure2Graph
from ocpmodels.models.base import BaseModel
from pymatgen.core import Element, Lattice, Structure
from torch_geometric.data import Data


class BaseMatGLEncoder(BaseModel):
    """Shared PyG-to-MatGL graph conversion for the M3GNet backbone."""

    def __init__(
        self,
        hidden_channels: int = 128,
        num_layers: int = 3,
        cutoff: float = 6.0,
        max_neighbors: int = 50,
        element_types=None,
        **kwargs,
    ):
        super().__init__()

        self.cutoff = float(cutoff)
        self.use_pbc = True
        self.otf_graph = True
        self.regress_forces = False
        self.max_neighbors = int(max_neighbors) if max_neighbors else None

        self.return_atom_embedding = bool(kwargs.pop("return_atom_embedding", False))
        self.include_state = bool(kwargs.pop("include_state", False))

        self.element_types = self._normalize_element_types(element_types)
        self.converter = Structure2Graph(
            element_types=self.element_types, cutoff=self.cutoff
        )

        self.skip_topk_trimming = False
        self.elem2idx = {sym: i for i, sym in enumerate(self.element_types)}
        self.output_proj = nn.Linear(hidden_channels, hidden_channels)
        self.atom_embed = nn.Embedding(len(self.element_types), hidden_channels)

    def _normalize_element_types(self, et):
        """Normalize element_types parameter to tuple of element symbols"""

        if et is None or (isinstance(et, str) and et.lower() in ("auto", "auto_u94")):
            return tuple(Element.from_Z(z).symbol for z in range(1, 95))  # H..Pu

        if isinstance(et, str):
            items = [s.strip() for s in et.split(",") if s.strip()]
        elif isinstance(et, (list, tuple)):
            items = list(et)
        else:
            raise ValueError(f"Bad element_types: {et}")

        syms = []
        for x in items:
            if isinstance(x, (int,)) or str(x).isdigit():
                syms.append(Element.from_Z(int(x)).symbol)
            else:
                syms.append(str(x).strip().title())  # e.g. 'si' -> 'Si'

        seen, out = set(), []
        for s in syms:
            if s not in seen:
                seen.add(s)
                out.append(s)
        return tuple(out)

    def _build_edge_feats(self, g, data, device):
        """Recompute radial edge features after any graph trimming."""

        for k in ("bond_dist", "edge_length", "r", "distance"):
            if k in g.edata:
                dists = g.edata[k].reshape(-1).to(device=device, dtype=torch.float32)
                break
        else:

            src, dst = g.edges()
            dists = (data.pos[dst] - data.pos[src]).norm(dim=-1).to(device=device)

        if "bond_dist" not in g.edata:
            g.edata["bond_dist"] = dists

        if getattr(self, "rbf_centers", None) is None:
            centers = torch.linspace(0, float(self.cutoff), steps=50, device=device)
            width = (centers[1] - centers[0]).item()
            self.register_buffer("rbf_centers", centers)
            self.rbf_width = width

        edge_feats = torch.exp(
            -0.5 * ((dists[:, None] - self.rbf_centers[None, :]) / self.rbf_width) ** 2
        )
        return edge_feats

    def _to_torch(self, x, device):
        """Convert numpy array to torch tensor and move to device"""
        if x is None:
            return None
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x)
        return x.to(device)

    def _edge_index_from_structure(self, data):
        """Convert one periodic PyG structure into a MatGL graph."""

        cell = getattr(data, "cell", None)
        if cell is None:
            cell = getattr(data, "lattice", None) or getattr(data, "lattice_mat", None)
        if cell is None:
            raise AttributeError("Data has no 'cell'/'lattice'")

        pos = getattr(data, "pos", None)
        if pos is None:
            raise AttributeError("Data has no 'pos'")

        cell = (
            cell.detach().cpu().numpy() if hasattr(cell, "detach") else np.array(cell)
        )
        pos = pos.detach().cpu().numpy() if hasattr(pos, "detach") else np.array(pos)

        if cell.size != 9:
            raise ValueError(f"Expected a 3-by-3 cell, got size {cell.size}")
        cell = cell.reshape(3, 3)

        z = getattr(data, "atomic_numbers", None)
        if z is None:
            z = getattr(data, "z", None)

        if z is None:
            raise AttributeError(
                "No atomic numbers found; available attributes: " f"{list(data.keys())}"
            )

        z = z.detach().cpu().tolist() if hasattr(z, "detach") else list(z)

        lattice = Lattice(cell)
        species = [Element.from_Z(int(zi)) for zi in z]
        struct = Structure(lattice, species, pos, coords_are_cartesian=True)

        g, _, edge_feats = self.converter.get_graph(struct)

        node_feats = []
        for zi in z:
            try:

                element_symbol = Element.from_Z(int(zi)).symbol
                if element_symbol in self.elem2idx:
                    node_feats.append(self.elem2idx[element_symbol])
                else:
                    raise ValueError(
                        f"Element {element_symbol} is absent from element_types"
                    )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid atomic number: {zi}") from exc

        node_feats = torch.tensor(node_feats, dtype=torch.long)

        device = getattr(data.pos, "device", torch.device("cpu"))

        g = g.to(device)

        E = g.num_edges()
        # Preserve MatGL's directed edge pairs unless a neighbor cap is requested.
        if (
            self.max_neighbors
            and self.max_neighbors > 0
            and E > 0
            and not getattr(self, "skip_topk_trimming", False)
        ):
            keep = torch.zeros(E, dtype=torch.bool, device=device)

            for i in range(g.num_nodes()):
                eids = g.out_edges(i, form="eid")
                if eids.numel() == 0:
                    continue
                k = min(int(self.max_neighbors), int(eids.numel()))
                keep[eids[:k]] = True

            assert keep.dtype == torch.bool, f"keep must be bool, got {keep.dtype}"
            assert (
                keep.device == g.device
            ), f"keep device {keep.device} != graph device {g.device}"
            assert (
                keep.shape[0] == g.num_edges()
            ), f"keep length {keep.shape[0]} != edges {g.num_edges()}"

            src, dst = g.edges()
            src = src[keep]
            dst = dst[keep]

            subg = dgl.graph(
                (src, dst), num_nodes=g.num_nodes(), idtype=g.idtype, device=g.device
            )

            for k, v in g.ndata.items():
                subg.ndata[k] = v

            for k, v in g.edata.items():
                subg.edata[k] = v[keep]

            g = subg

        edge_feats = self._build_edge_feats(g, data, device)

        assert (
            edge_feats.dim() == 2 and edge_feats.size(0) == g.num_edges()
        ), f"edge_feats {tuple(edge_feats.shape)} vs E {g.num_edges()}"

        device = (
            data.pos.device
            if hasattr(data, "pos") and data.pos is not None
            else torch.device("cpu")
        )

        if hasattr(data, "pos") and data.pos is not None:
            g.ndata["pos"] = data.pos.to(device=device, dtype=torch.float32)
        else:

            raise ValueError("The current batch has no atomic positions")

        if "pbc_offshift" not in g.edata:
            g.edata["pbc_offshift"] = torch.zeros(
                (g.num_edges(), 3), device=device, dtype=torch.float32
            )

        if "pbc_offset" not in g.edata and "pbc_offshift" in g.edata:
            g.edata["pbc_offset"] = g.edata["pbc_offshift"]
        if "pbc_offshift" not in g.edata and "pbc_offset" in g.edata:
            g.edata["pbc_offshift"] = g.edata["pbc_offset"]

        if "pos" not in g.ndata:
            for k in ("R", "positions", "coords"):
                if k in g.ndata:
                    g.ndata["pos"] = g.ndata.pop(k).to(
                        device=device, dtype=torch.float32
                    )
                    break

        g = g.to(device)
        node_feats = self._to_torch(node_feats, device)
        edge_feats = self._to_torch(edge_feats, device)

        device = data.pos.device if hasattr(data, "pos") else node_feats.device

        num_nodes = g.num_nodes()
        if isinstance(node_feats, torch.Tensor):
            node_idx = node_feats.detach().cpu().tolist()
        else:
            node_idx = list(node_feats)

        if len(node_idx) != num_nodes:
            z_trimmed = (
                z[:num_nodes] if len(z) > num_nodes else z + [6] * (num_nodes - len(z))
            )
            node_idx = []
            for zi in z_trimmed:
                sym = Element.from_Z(int(zi)).symbol
                node_idx.append(self.elem2idx.get(sym, self.elem2idx.get("C", 0)))

        node_feats = torch.as_tensor(node_idx, dtype=torch.long, device=device).view(-1)

        edge_feats = edge_feats.to(dtype=torch.float, device=device)

        return g, node_feats, edge_feats

    def _forward_single(self, d):
        """Encode one structure and return atom-level features."""
        g, node_feats, edge_feats = self._convert_pyg_to_matgl(d)

        # Create state features (batch-level)
        batch_size = 1
        state_feats = torch.zeros(batch_size, 1, device=d.pos.device)

        node_out = self._forward_matgl(g, node_feats, edge_feats, state_feats)

        if self.return_atom_embedding:
            node_hidden = None
            for k in ("node_hidden", "node_embedding", "h", "x", "feat", "atom_feat"):
                if k in g.ndata:
                    cand = g.ndata[k]

                    if (
                        isinstance(cand, torch.Tensor)
                        and cand.dim() >= 2
                        and cand.size(-1) >= self.output_proj.in_features
                    ):
                        node_hidden = cand
                        break
            if node_hidden is not None:
                node_out = node_hidden.to(dtype=torch.float32)
            else:

                node_out = self.atom_embed(node_feats)
        else:

            if node_out.dim() == 0:

                N = g.num_nodes()
                hidden_channels = self.output_proj.in_features
                node_out = (
                    node_out.unsqueeze(0).unsqueeze(0).expand(N, hidden_channels)
                )  # [N, hidden_channels]
            elif node_out.dim() == 1 and node_out.size(0) == 1:

                N = g.num_nodes()
                hidden_channels = self.output_proj.in_features
                node_out = node_out.unsqueeze(0).expand(N, hidden_channels)

        if not isinstance(node_out, torch.Tensor):
            node_out = torch.as_tensor(node_out, dtype=torch.float32, device=g.device)
        if node_out.dim() == 1:
            node_out = node_out.view(-1, 1)
        if node_out.size(-1) != self.output_proj.in_features:

            node_out = self.atom_embed(node_feats)

        # Project to required output dimension
        node_out = self.output_proj(node_out)

        return node_out

    def _convert_pyg_to_matgl(self, data):
        """Convert PyG data to MatGL format using Structure2Graph"""

        g, node_feats, edge_feats = self._edge_index_from_structure(data)

        if node_feats is None:

            atomic_numbers = data.atomic_numbers.long()
            num_nodes = atomic_numbers.size(0)
            node_feats = torch.zeros(num_nodes, 100, device=atomic_numbers.device)
            node_feats.scatter_(1, atomic_numbers.unsqueeze(1) - 1, 1)

        if edge_feats is None:

            num_edges = g.num_edges()
            edge_feats = torch.zeros(num_edges, 100, device=data.pos.device)

        return g, node_feats, edge_feats

    def forward(self, data):
        """Forward pass through MatGL model with batch handling"""

        if isinstance(data, list):
            outs = [self._forward_single(d) for d in data]
            return torch.cat(outs, dim=0)

        if hasattr(data, "batch") and hasattr(data, "cell"):
            cell_dim = data.cell.dim()
            if cell_dim in (3, 4):
                if cell_dim == 3:
                    B = data.cell.shape[0]
                    get_cell = lambda b: data.cell[b]
                else:

                    B = data.cell.shape[0]
                    get_cell = lambda b: data.cell[b, 0]

                pos = data.pos
                batch_idx = data.batch

                z = getattr(data, "atomic_numbers", None)
                if z is None:
                    z = getattr(data, "z", None)
                if z is None:
                    raise AttributeError("Data has no 'atomic_numbers' or 'z'")

                outs = []
                for b in range(B):
                    mask = batch_idx == b
                    d = Data()
                    d.pos = pos[mask]
                    if hasattr(data, "atomic_numbers"):
                        d.atomic_numbers = z[mask]
                    else:
                        d.z = z[mask]
                    d.cell = get_cell(b)

                    outs.append(self._forward_single(d))
                return torch.cat(outs, dim=0)

        return self._forward_single(data)

    def _forward_matgl(self, graph, node_feats, edge_feats, state_feats):
        """Abstract method to be implemented by subclasses"""
        raise NotImplementedError


class MatGLM3GNetEncoder(BaseMatGLEncoder):
    """MatGL M3GNet encoder wrapper"""

    def __init__(
        self,
        hidden_channels: int = 128,
        num_layers: int = 3,
        cutoff: float = 6.0,
        max_neighbors: int = 50,
        **kwargs,
    ):
        super().__init__(hidden_channels, num_layers, cutoff, max_neighbors, **kwargs)

        # Initialize M3GNet model with correct MatGL 1.3.0 API
        try:
            # Try new API first (MatGL 1.3.0+)

            self.m3gnet = M3GNet(
                element_types=self.element_types,
                dim_node_embedding=32,
                dim_edge_embedding=32,
                dim_state_embedding=16,
                ntypes_state=1,
                nblocks=2,
                cutoff=cutoff,
                units=32,
                is_intensive=True,
            )
        except TypeError as e:
            # Fallback to simpler initialization for older versions
            try:
                self.m3gnet = M3GNet(
                    element_types=(
                        "H",
                        "He",
                        "Li",
                        "Be",
                        "B",
                        "C",
                        "N",
                        "O",
                        "F",
                        "Ne",
                        "Na",
                        "Mg",
                        "Al",
                        "Si",
                        "P",
                        "S",
                        "Cl",
                        "Ar",
                        "K",
                        "Ca",
                        "Sc",
                        "Ti",
                        "V",
                        "Cr",
                        "Mn",
                        "Fe",
                        "Co",
                        "Ni",
                        "Cu",
                        "Zn",
                        "Ga",
                        "Ge",
                        "As",
                        "Se",
                        "Br",
                        "Kr",
                        "Rb",
                        "Sr",
                        "Y",
                        "Zr",
                        "Nb",
                        "Mo",
                        "Tc",
                        "Ru",
                        "Rh",
                        "Pd",
                        "Ag",
                        "Cd",
                        "In",
                        "Sn",
                        "Sb",
                        "Te",
                        "I",
                        "Xe",
                        "Cs",
                        "Ba",
                        "La",
                        "Ce",
                        "Pr",
                        "Nd",
                        "Pm",
                        "Sm",
                        "Eu",
                        "Gd",
                        "Tb",
                        "Dy",
                        "Ho",
                        "Er",
                        "Tm",
                        "Yb",
                        "Lu",
                        "Hf",
                        "Ta",
                        "W",
                        "Re",
                        "Os",
                        "Ir",
                        "Pt",
                        "Au",
                        "Hg",
                        "Tl",
                        "Pb",
                        "Bi",
                        "Ac",
                        "Th",
                        "Pa",
                        "U",
                        "Np",
                        "Pu",
                    ),
                    dim_node_embedding=hidden_channels,
                    dim_edge_embedding=hidden_channels,
                    ntypes_state=1,
                    nblocks=num_layers,
                    cutoff=cutoff,
                    units=hidden_channels,
                )
            except Exception as e2:
                raise RuntimeError(
                    f"Failed to initialize M3GNet: {e2}. Original error: {e}"
                )

    def _forward_matgl(self, graph, node_feats, edge_feats, state_feats):
        """Forward pass through M3GNet"""
        # ====== before calling self.m3gnet(...) ======
        dev = node_feats.device

        try:
            import dgl

            graph = dgl.to_device(graph, dev)
        except Exception:
            pass

        # node_attr: long + 1D
        node_feats = torch.as_tensor(node_feats, dtype=torch.long, device=dev).view(-1)

        # edge_attr: float + 2D
        edge_feats = torch.as_tensor(edge_feats, dtype=torch.float, device=dev)
        if edge_feats.dim() == 1:
            edge_feats = edge_feats.view(-1, 1)
        assert edge_feats.shape[0] == graph.num_edges()

        batch_size = getattr(graph, "batch_size", None)
        if batch_size is None:
            try:
                batch_size = int(graph.batch_num_nodes().shape[0])
            except Exception:
                batch_size = 1

        if state_feats is None or (
            isinstance(state_feats, torch.Tensor) and state_feats.numel() == 0
        ):
            state_feats = torch.zeros((batch_size, 1), dtype=torch.float32, device=dev)
        else:
            state_feats = torch.as_tensor(state_feats, dtype=torch.float32, device=dev)
            if state_feats.dim() == 0:
                state_feats = state_feats.view(1, 1).expand(batch_size, 1)
            elif state_feats.dim() == 1:
                if state_feats.shape[0] == batch_size:
                    state_feats = state_feats.view(batch_size, 1)
                elif state_feats.shape[0] == 1:
                    state_feats = state_feats.view(1, 1).expand(batch_size, 1)
                else:
                    state_feats = torch.zeros(
                        (batch_size, 1), dtype=torch.float32, device=dev
                    )
            elif state_feats.dim() >= 2:
                if state_feats.shape[0] != batch_size:
                    if state_feats.shape[0] == 1:
                        state_feats = state_feats.expand(batch_size, -1)
                    else:
                        state_feats = state_feats[:batch_size]

        assert node_feats.dtype == torch.long and node_feats.dim() == 1

        # Call M3GNet
        graph.ndata["node_type"] = node_feats
        try:
            if self.include_state:

                if state_feats is None or (
                    isinstance(state_feats, torch.Tensor) and state_feats.numel() == 0
                ):
                    bs = getattr(graph, "batch_size", 1)
                    state_feats = torch.zeros((bs, 1), dtype=torch.float32, device=dev)
                else:
                    state_feats = torch.as_tensor(
                        state_feats, dtype=torch.float32, device=dev
                    )
                    if state_feats.dim() == 1:
                        state_feats = state_feats.view(-1, 1)
                output = self.m3gnet(graph, state_attr=state_feats)
            else:
                output = self.m3gnet(graph)
        except Exception:
            # Fallback
            output = self.m3gnet(graph)

        # Clean potential NaN/Inf from model output to avoid propagating into loss
        if isinstance(output, torch.Tensor):
            output = torch.nan_to_num(output, nan=0.0, posinf=1e6, neginf=-1e6)
        return output
