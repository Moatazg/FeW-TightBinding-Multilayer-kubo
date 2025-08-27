# Multilayer Fe/W Tight-Binding (s–d basis, Python)

This package implements the tight-binding workflow from the Mathematica notebooks:

- Build **finite Fe/W multilayers along z** (e.g., 3Fe+3W or 3Fe+6W)  
- Treat the system as **periodic in-plane** (*kx, ky* in a 2D Brillouin zone)  
- Compute **band structures** along Γ–X–M–Γ  
- Compute **density of states** (total and layer-resolved)  
- Estimate in-plane conductivity **σₓₓ** using a simplified Kubo–Greenwood formula  

---

## 1. Model Overview

### Basis
- Each atomic layer hosts **1 s orbital** + **5 d orbitals** (`dxy, dyz, dxz, dx²−y², dz²`)  
- Spin is included explicitly: ↑ and ↓ blocks are independent (no spin-flip hopping)  
- Dimension = (# layers) × (6 orbitals) × 2 (spins)

### Hamiltonian structure
The Hamiltonian is block-structured by layers and spins:

\[
H = H_\text{onsite} + H_\text{in-plane}(k_x,k_y) + H_\text{interlayer}
\]

- **On-site block (per layer & spin):**  
  \[
  \varepsilon_{orb} = E_0 + \varepsilon^\text{mat}_{orb} \pm \tfrac{1}{2}\Delta
  \]  
  - \(E_0\): global energy-zero shift (aligns Fe/W bands)  
  - \(\varepsilon^\text{mat}_{orb}\): orbital-dependent onsite (s, d)  
  - \(\Delta\): exchange splitting for Fe (d orbitals only, spin ↑ gets +Δ/2, ↓ gets −Δ/2)  
  - For W, Δ = 0 (non-magnetic)

- **In-plane block (per layer):**  
  Effective diagonal dispersions mimicking nearest-neighbor tight-binding in a square lattice:  
  \[
  \epsilon(k_x,k_y) = 2t (\cos k_x + \cos k_y) + 4t' \cos k_x \cos k_y
  \]  
  - Separate parameters for s and d orbitals (`t_inplane`, `t_inplane_2`)

- **Interlayer coupling (between layer l and l+1):**  
  Diagonal couplings for s and d channels:  
  \[
  T = \text{diag}(t_s, t_d, t_d, t_d, t_d, t_d)
  \]  
  with values depending on the pair (Fe–Fe, W–W, Fe–W)

### Brillouin Zone
- System is finite along z (open boundary conditions)  
- Periodic in-plane (kx, ky) ∈ [−π, π]²  
- High-symmetry path used: Γ(0,0) → X(π,0) → M(π,π) → Γ(0,0)

---

## 2. Observables

### Band structure
At each k-point along Γ–X–M–Γ:
1. Build H(kx, ky)
2. Diagonalize → eigenvalues plotted vs k

### Density of States (DOS)
\[
\text{DOS}(E) = \frac{1}{N_k}\sum_{k,n} \delta_\eta(E - E_{n,k})
\]

- Lorentzian broadening:
  \[
  \delta_\eta(E) = \frac{1}{\pi}\frac{\eta}{(E)^2 + \eta^2}
  \]  
- Layer-resolved DOS from eigenvector weights on each layer

### Conductivity (Kubo–Greenwood, σₓₓ)
\[
\sigma_{xx} \approx \frac{\pi e^2}{\hbar N_k} \sum_{k,n \neq m} (f_n - f_m) 
|\langle n | v_x | m \rangle|^2 \, \delta_\eta(E_n - E_m)
\]

- \(f_n\): Fermi-Dirac occupation  
- \(v_x = \tfrac{1}{\hbar}\partial H / \partial k_x\)  
- Units are arbitrary unless scaled with real lattice constants

---

## 3. Assumptions & Simplifications

- **Diagonal hoppings only.** No full Slater–Koster angular structure (yet).  
- **Independent spins.** Spin–orbit coupling neglected.  
- **Toy parameters.** Numbers in `make_default_materials()` and `make_default_stack_params()` are illustrative, not fitted.  
- **Small k-mesh.** Default nk = 24; increase for smoother DOS.  
- **Finite stack only.** No repeated superlattice assumed along z.

---

## 4. Running the Code

### Install
```bash
pip install -r requirements.txt
```

### Quick examples
```bash
python run_examples.py
```

This creates outputs in:
- `output/case_3Fe3W/`  
- `output/case_3Fe6W/`  

Files:
- `bands.png`, `bands.csv`  
- `dos_total.png`, `dos_total.csv`  
- `dos_layers.png`, `dos_layers.csv`  
- `sigma_xx.txt`

### Custom run
```bash
python multilayer_tb.py --layers Fe,Fe,Fe,W,W,W,W,W,W --E0 0.2 --outdir output/mycase
```

---

## 5. How to Match the Original Notebooks

- Replace diagonal hoppings with **full Slater–Koster integrals**  
- Use **actual Fe/W onsite energies** and **exchange splittings**  
- Increase k-mesh (`nk_dos ≥ 60`) for converged DOS  
- Adjust broadening η (default 0.03 eV)  

---

