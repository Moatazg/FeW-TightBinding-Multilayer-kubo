#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multilayer Fe/W tight-binding (s–d basis) with:
- Finite stack along z (Fe and W layers)
- Periodic in-plane (kx, ky)
- Bands on a high-symmetry path (Γ–X–M–Γ for square BZ)
- DOS (total + layer-resolved)
- Simple Kubo–Greenwood σ_xx (static, with Lorentzian broadening)

This is a reference implementation focused on clarity and extensibility.
It uses a simplified s–d model with effective diagonal hoppings, but exposes
hooks to replace with full Slater–Koster matrices. All energies are in eV.
"""
import numpy as np
import math
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
from numpy.linalg import eigh

# Physical constants (set to 1 for simplicity; scale later if needed)
HBAR = 1.0
E_CHARGE = 1.0

# ----------------------- Orbital / basis utilities ---------------------------
SD_ORBITALS = ["s", "dxy", "dyz", "dxz", "dx2y2", "dz2"]
N_D = 5
N_SD = 1 + N_D

def sd_basis_index(orb: str) -> int:
    return SD_ORBITALS.index(orb)

# ------------------------- Data classes for params ---------------------------
@dataclass
class MaterialParams:
    name: str
    # Onsite energies (relative to global E0) for s and each d orbital
    onsite: Dict[str, float]  # keys in SD_ORBITALS
    # Exchange splitting (Fe only typically), applied to d orbitals (±Delta/2 for spin up/down)
    d_exchange: float = 0.0
    # In-plane effective hoppings: dict with keys 's','d' for nearest neighbors (cos kx + cos ky)
    t_inplane: Dict[str, float] = field(default_factory=lambda: {"s": -1.0, "d": -0.5})
    # Optional second-neighbor in-plane hoppings (cos kx cos ky) if desired
    t_inplane_2: Dict[str, float] = field(default_factory=dict)

@dataclass
class StackParams:
    lattice_a: float = 1.0     # lattice constant (arbitrary units)
    E0: float = 0.0            # global energy zero shift (eV)
    temperature: float = 0.025 # Fermi-Dirac temperature kT (eV); ~room temp ~0.025 eV
    eta: float = 0.02          # Lorentzian broadening (eV) for DOS and Kubo
    # Interlayer couplings between adjacent z-layers (nearest-neighbor along z).
    # Dict keyed by tuple (matA, matB) in that order for A@z and B@z+1; values are dicts:
    #   {"s": t_ss_z, "d": t_dd_z}
    t_interlayer: Dict[Tuple[str,str], Dict[str, float]] = field(default_factory=dict)

# ------------------------ Model construction (spin) --------------------------
class MultilayerModel:
    """
    Finite along z with N_layers, periodic in-plane (kx, ky).
    Spin-resolved as two uncoupled blocks (up / down). Exchange only shifts d-levels in Fe.
    """
    def __init__(
        self,
        layers: List[str],              # e.g., ["Fe","Fe","Fe","W","W","W"]
        materials: Dict[str, MaterialParams],
        stack: StackParams,
        fermi_level: float = 0.0
    ) -> None:
        self.layers = layers
        self.materials = materials
        self.stack = stack
        self.Ef = fermi_level
        self.n_layers = len(layers)
        self.n_orbital = N_SD
        self.n_spin = 2
        self.dim = self.n_layers * self.n_orbital * self.n_spin
        # Precompute block index ranges for convenience
        self._layer_spin_orb_indices = []
        idx = 0
        for l in range(self.n_layers):
            for s in range(self.n_spin):
                self._layer_spin_orb_indices.append((l, s, idx, idx+self.n_orbital))
                idx += self.n_orbital

    # -------------------- Onsite block per (layer, spin) ---------------------
    def _onsite_block(self, l: int, spin: int) -> np.ndarray:
        mat = self.materials[self.layers[l]]
        H0 = np.zeros((self.n_orbital, self.n_orbital), dtype=float)
        # onsite = E0 + material onsite
        for i, orb in enumerate(SD_ORBITALS):
            e = self.stack.E0 + mat.onsite.get(orb, 0.0)
            # Add exchange splitting to d orbitals (spin: 0->up:+Δ/2, 1->down:-Δ/2)
            if orb != "s" and abs(mat.d_exchange) > 0:
                delta = 0.5 * mat.d_exchange * (+1 if spin == 0 else -1)
                e += delta
            H0[i, i] = e
        return H0

    # --------------------- In-plane block per (layer) ------------------------
    def _inplane_block(self, l: int, kx: float, ky: float) -> np.ndarray:
        mat = self.materials[self.layers[l]]
        Hk = np.zeros((self.n_orbital, self.n_orbital), dtype=float)
        # Simplified diagonal in-plane dispersions; extend with SK as needed.
        # Nearest-neighbor term ~ 2 t (cos kx + cos ky)
        csum = 2.0 * (math.cos(kx) + math.cos(ky))
        if "s" in mat.t_inplane:
            Hk[0, 0] += mat.t_inplane["s"] * csum
        if "d" in mat.t_inplane:
            for i in range(1, self.n_orbital):
                Hk[i, i] += mat.t_inplane["d"] * csum
        # Optional 2nd neighbor term ~ 4 t cos kx cos ky
        if mat.t_inplane_2:
            c2 = 4.0 * math.cos(kx) * math.cos(ky)
            if "s" in mat.t_inplane_2:
                Hk[0, 0] += mat.t_inplane_2["s"] * c2
            if "d" in mat.t_inplane_2:
                for i in range(1, self.n_orbital):
                    Hk[i, i] += mat.t_inplane_2["d"] * c2
        return Hk

    # --------------- Interlayer coupling block between l and l+1 -------------
    def _interlayer_block(self, l: int) -> np.ndarray:
        A = self.layers[l]
        B = self.layers[l+1]
        key = (A, B)
        if key not in self.stack.t_interlayer:
            key = (B, A)
            if key not in self.stack.t_interlayer:
                raise KeyError(f"No interlayer params for pair ({A},{B})")
        params = self.stack.t_interlayer[key]
        T = np.zeros((self.n_orbital, self.n_orbital), dtype=float)
        # Simple diagonal interlayer couplings; extend with SK matrix later.
        t_s = params.get("s", 0.0)
        t_d = params.get("d", 0.0)
        T[0, 0] = t_s
        for i in range(1, self.n_orbital):
            T[i, i] = t_d
        return T

    # -------------------------- Velocity operator ----------------------------
    def velocity_operator_x(self, kx: float, ky: float) -> np.ndarray:
        """
        v_x = (1/ħ) ∂H/∂kx for the full spinful Hamiltonian.
        Given our simplified in-plane diagonal cos-term:
            ∂/∂kx [2 t cos kx] = -2 t sin kx
        """
        vx = np.zeros((self.dim, self.dim), dtype=float)
        for l in range(self.n_layers):
            for s in range(self.n_spin):
                _, _, a, b = self._layer_spin_orb_indices[l*self.n_spin + s]
                mat = self.materials[self.layers[l]]
                # Diagonal derivatives
                dsum = -2.0 * math.sin(kx)
                if "s" in mat.t_inplane:
                    vx[a + 0, a + 0] += (mat.t_inplane["s"] * dsum) / HBAR
                if "d" in mat.t_inplane:
                    for i in range(1, self.n_orbital):
                        vx[a + i, a + i] += (mat.t_inplane["d"] * dsum) / HBAR
                if mat.t_inplane_2:
                    # ∂/∂kx [4 t cos kx cos ky] = -4 t sin kx cos ky
                    d2 = -4.0 * math.sin(kx) * math.cos(ky)
                    if "s" in mat.t_inplane_2:
                        vx[a + 0, a + 0] += (mat.t_inplane_2["s"] * d2) / HBAR
                    if "d" in mat.t_inplane_2:
                        for i in range(1, self.n_orbital):
                            vx[a + i, a + i] += (mat.t_inplane_2["d"] * d2) / HBAR
        return vx

    # ---------------------------- H(kx,ky) -----------------------------------
    def hamiltonian(self, kx: float, ky: float) -> np.ndarray:
        H = np.zeros((self.dim, self.dim), dtype=float)
        # Onsite + in-plane per (layer, spin)
        for l in range(self.n_layers):
            for s in range(self.n_spin):
                _, _, a, b = self._layer_spin_orb_indices[l*self.n_spin + s]
                H[a:b, a:b] += self._onsite_block(l, s)
                H[a:b, a:b] += self._inplane_block(l, kx, ky)
        # Interlayer coupling between l and l+1 (same for both spins)
        for l in range(self.n_layers - 1):
            T = self._interlayer_block(l)
            for s in range(self.n_spin):
                _, _, a, b = self._layer_spin_orb_indices[l*self.n_spin + s]
                _, _, c, d = self._layer_spin_orb_indices[(l+1)*self.n_spin + s]
                H[a:b, c:d] += T
                H[c:d, a:b] += T.T
        return H

    # -------------------------- Fermi-Dirac ----------------------------------
    def f_occ(self, E: np.ndarray) -> np.ndarray:
        kT = self.stack.temperature
        if kT <= 0:
            return (E < self.Ef).astype(float)
        x = (E - self.Ef) / max(kT, 1e-12)
        # prevent overflow
        x = np.clip(x, -700, 700)
        return 1.0 / (1.0 + np.exp(x))

    # --------------------------- Bands on a path -----------------------------
    def k_path(self, n_per_segment: int = 50):
        """
        Square lattice path: Γ(0,0) → X(π,0) → M(π,π) → Γ(0,0)
        Returns: k_points (list of (kx,ky)), tick_positions, tick_labels
        """
        G = (0.0, 0.0)
        X = (math.pi, 0.0)
        M = (math.pi, math.pi)
        path = [G, X, M, G]
        kpts = []
        ticks = [0]
        labels = [r"$\Gamma$", "X", "M", r"$\Gamma$"]
        total = 0
        for i in range(len(path)-1):
            k0 = np.array(path[i])
            k1 = np.array(path[i+1])
            for t in np.linspace(0, 1, n_per_segment, endpoint=False):
                k = k0*(1-t) + k1*t
                kpts.append((float(k[0]), float(k[1])))
                total += 1
            ticks.append(total)
        # Append last point
        kpts.append(path[-1])
        ticks[-1] = len(kpts)-1
        return kpts, ticks, labels

    def bands_along_path(self, n_per_segment: int = 50) -> Tuple[np.ndarray, np.ndarray]:
        kpts, _, _ = self.k_path(n_per_segment)
        n_k = len(kpts)
        evals = []
        for (kx, ky) in kpts:
            Hk = self.hamiltonian(kx, ky)
            w, _ = eigh(Hk)
            evals.append(w)
        evals = np.array(evals)  # shape (n_k, dim)
        ks = np.arange(n_k)
        return ks, evals

    # ------------------------------- DOS -------------------------------------
    def dos(self, nk: int = 24, E_grid: np.ndarray = None, layer_resolved: bool = True):
        """
        DOS(E) = (1/Nk) ∑_k ∑_n δ_eta(E - Enk)
        Layer-resolved uses |ψ_{n,k}(layer)|^2 as weights.
        """
        if E_grid is None:
            E_grid = np.linspace(-8.0, 8.0, 801)  # eV
        eta = max(self.stack.eta, 1e-6)
        dos_total = np.zeros_like(E_grid)
        dos_layers = np.zeros((self.n_layers, len(E_grid))) if layer_resolved else None

        kxs = np.linspace(-math.pi, math.pi, nk, endpoint=False)
        kys = np.linspace(-math.pi, math.pi, nk, endpoint=False)
        for kx in kxs:
            for ky in kys:
                Hk = self.hamiltonian(kx, ky)
                w, v = eigh(Hk)
                # Lorentzian broadening
                for n, En in enumerate(w):
                    L = (1.0/math.pi) * eta / ((E_grid - En)**2 + eta**2)
                    dos_total += L
                    if layer_resolved:
                        # weight by probability on each layer (sum over spin & orbitals in that layer)
                        psi = v[:, n]
                        for l in range(self.n_layers):
                            wsum = 0.0
                            for s in range(self.n_spin):
                                _, _, a, b = self._layer_spin_orb_indices[l*self.n_spin + s]
                                wsum += np.sum(np.abs(psi[a:b])**2)
                            dos_layers[l, :] += wsum * L
        dos_total /= (nk*nk)
        if layer_resolved:
            dos_layers /= (nk*nk)
        return E_grid, dos_total, dos_layers

    # ------------------------ Simple Kubo–Greenwood σ_xx ---------------------
    def sigma_xx(self, nk: int = 16) -> float:
        """
        Static σ_xx at ω→0 using a Kubo–Greenwood-like estimator with Lorentzian broadening.
        σ_xx ≈ (π e^2 / ħ Nk) ∑_k ∑_{n≠m} (f_n - f_m) |⟨n|v_x|m⟩|^2 δ_eta(En-Em)
        Units are arbitrary here unless you scale by lattice, ħ, and e properly.
        """
        eta = max(self.stack.eta, 1e-3)
        kxs = np.linspace(-math.pi, math.pi, nk, endpoint=False)
        kys = np.linspace(-math.pi, math.pi, nk, endpoint=False)
        pref = math.pi * (E_CHARGE**2) / HBAR
        total = 0.0
        Nk = nk * nk
        for kx in kxs:
            for ky in kys:
                Hk = self.hamiltonian(kx, ky)
                vx = self.velocity_operator_x(kx, ky)
                w, U = eigh(Hk)
                f = self.f_occ(w)
                # Transform vx into band basis: Vnm = U^T vx U
                V = U.T @ (vx @ U)
                for n in range(len(w)):
                    for m in range(len(w)):
                        if n == m:
                            continue
                        dE = w[n] - w[m]
                        L = (1.0/math.pi) * eta / (dE*dE + eta*eta)
                        total += (f[n] - f[m]) * (V[n, m]*V[m, n]).real * L
        return pref * total / Nk

# -------------------------- Helper: presets ----------------------------------
def make_default_materials() -> Dict[str, MaterialParams]:
    """
    Returns toy parameters for Fe and W that run end-to-end.
    Replace with calibrated values later.
    """
    Fe = MaterialParams(
        name="Fe",
        onsite={"s": 2.0, "dxy": -1.0, "dyz": -1.0, "dxz": -1.0, "dx2y2": -0.8, "dz2": -0.9},
        d_exchange=1.2,  # eV, splits d-manifold between spins
        t_inplane={"s": -1.0, "d": -0.6},
        t_inplane_2={"s": 0.2, "d": 0.1},
    )
    W = MaterialParams(
        name="W",
        onsite={"s": 3.0, "dxy": 0.5, "dyz": 0.5, "dxz": 0.5, "dx2y2": 0.6, "dz2": 0.4},
        d_exchange=0.0,
        t_inplane={"s": -0.8, "d": -0.4},
        t_inplane_2={"s": 0.15, "d": 0.05},
    )
    return {"Fe": Fe, "W": W}

def make_default_stack_params() -> StackParams:
    return StackParams(
        lattice_a=1.0,
        E0=0.0,
        temperature=0.025,
        eta=0.03,
        t_interlayer={
            ("Fe","Fe"): {"s": -0.9, "d": -0.5},
            ("W","W"):   {"s": -0.7, "d": -0.35},
            ("Fe","W"):  {"s": -0.8, "d": -0.45},
        }
    )

# ----------------------------- Convenience -----------------------------------
def build_model(layers: List[str], E0: float = 0.0) -> MultilayerModel:
    mats = make_default_materials()
    sp = make_default_stack_params()
    sp.E0 = E0
    return MultilayerModel(layers=layers, materials=mats, stack=sp, fermi_level=0.0)

# ------------------------------- I/O utils -----------------------------------
def save_csv(filepath: str, data: np.ndarray, header: str = ""):
    import os
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    np.savetxt(filepath, data, delimiter=",", header=header)

def plot_bands(ks: np.ndarray, evals: np.ndarray, ticks, labels, filepath: str):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(7,4))
    plt.plot(ks, evals, linewidth=0.8)
    for t in ticks:
        plt.axvline(t, linestyle="--", linewidth=0.7)
    plt.xticks(ticks, labels)
    plt.ylabel("Energy (eV)")
    plt.xlabel("k-path")
    plt.tight_layout()
    plt.savefig(filepath, dpi=150)
    plt.close()

def plot_dos(E: np.ndarray, dos: np.ndarray, filepath: str, ylabel: str = "DOS (arb.)"):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(5,4))
    plt.plot(E, dos, linewidth=1.0)
    plt.xlabel("Energy (eV)")
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(filepath, dpi=150)
    plt.close()

def plot_layer_dos(E: np.ndarray, layer_dos: np.ndarray, filepath: str):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(6,4))
    for l in range(layer_dos.shape[0]):
        plt.plot(E, layer_dos[l], linewidth=0.9, label=f"Layer {l}")
    plt.xlabel("Energy (eV)")
    plt.ylabel("Layer DOS (arb.)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(filepath, dpi=150)
    plt.close()

# ------------------------------ CLI / Demo -----------------------------------
def demo_case(layers: List[str], outdir: str, E0: float = 0.0, nk_dos: int = 24, nseg_bands: int = 40):
    import os
    os.makedirs(outdir, exist_ok=True)
    model = build_model(layers, E0=E0)

    # Bands
    ks, evals = model.bands_along_path(n_per_segment=nseg_bands)
    kpts, ticks, labels = model.k_path(n_per_segment=nseg_bands)
    plot_bands(ks, evals, ticks, labels, os.path.join(outdir, "bands.png"))
    save_csv(os.path.join(outdir, "bands.csv"), np.column_stack([ks, evals]), header="k_index," + ",".join([f"E{i}" for i in range(evals.shape[1])]))

    # DOS
    E_grid, dos_tot, dos_layers = model.dos(nk=nk_dos, layer_resolved=True)
    plot_dos(E_grid, dos_tot, os.path.join(outdir, "dos_total.png"))
    save_csv(os.path.join(outdir, "dos_total.csv"), np.column_stack([E_grid, dos_tot]), header="E,DOS_total")
    plot_layer_dos(E_grid, dos_layers, os.path.join(outdir, "dos_layers.png"))
    # Save layer-resolved DOS
    dl = np.column_stack([E_grid] + [dos_layers[i] for i in range(dos_layers.shape[0])])
    save_csv(os.path.join(outdir, "dos_layers.csv"), dl, header="E," + ",".join([f"layer{i}" for i in range(dos_layers.shape[0])]))

    # Kubo σ_xx
    sigma = model.sigma_xx(nk=12)  # keep small for speed
    with open(os.path.join(outdir, "sigma_xx.txt"), "w") as f:
        f.write(f"sigma_xx (arb. units) = {sigma}\n")

def main():
    import argparse, os, json
    parser = argparse.ArgumentParser(description="Multilayer Fe/W TB demo (s–d)")
    parser.add_argument("--layers", type=str, default="Fe,Fe,Fe,W,W,W", help="Comma-separated list of layers, e.g., Fe,Fe,Fe,W,W,W")
    parser.add_argument("--E0", type=float, default=0.0, help="Energy-zero shift (eV)")
    parser.add_argument("--outdir", type=str, default="output", help="Output directory")
    parser.add_argument("--nk_dos", type=int, default=24, help="k-mesh per axis for DOS")
    parser.add_argument("--nseg_bands", type=int, default=40, help="points per segment for band path")
    args = parser.parse_args()

    layers = [x.strip() for x in args.layers.split(",") if x.strip()]
    outdir = args.outdir
    demo_case(layers, outdir, E0=args.E0, nk_dos=args.nk_dos, nseg_bands=args.nseg_bands)

if __name__ == "__main__":
    main()
