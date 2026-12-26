# Megakaryocyte (MK) TEM Ultrastructure & Differential Diagnosis Guide

This reference summarizes evidence-based TEM ultrastructural identification rules for megakaryocyte (MK) organelles, tailored for two-tier Hitachi HT7800 workflows (`5,000×` ≈ `2.98 nm/px` and `15,000×` ≈ `0.99 nm/px`).

Primary literature foundations:
- **Eckly et al. (2014), *Blood*** — Demarcation Membrane System (DMS) biogenesis from perinuclear pre-DMS, plasma-membrane continuity, trans-Golgi membrane supply, and ER lipid-transfer contacts.
- **Schulze et al. (2006), *Blood*** — PIP₂-enriched DMS membrane architecture and proplatelet membrane reservoir.
- **Heijnen et al. (1998), *Blood*** — Platelet α-granule biogenesis via **MVB I** (intraluminal vesicles only) → **MVB II** (intraluminal vesicles + condensing electron-dense matrix) → mature **α-granules**.

---

## 1. Magnification-Stratified Annotation Scope

| Tier | Typical Mag / Scale | Primary Labels | Scientific Caveat |
| :--- | :--- | :--- | :--- |
| **Low-mag** | `4,000–7,000×` (`2.1–3.7 nm/px`) | `Cyto`, `Nu`, `DMS`, `DMS_candidate`, `GA` | Single 2D `5,000×` sections **cannot prove 3D DMS continuity** with the plasma membrane and **cannot reliably separate α-granules, δ-granules, and lysosomes**. Anucleate cytoplasmic profiles cannot be staged as intact MKs. |
| **High-mag** | `10,000–20,000×` (`0.75–1.5 nm/px`) | Instances: `Mito`, `aGr`, `dGr`, `Gr`, `V`, `MVB`, `Ly`<br>Domains: `DMS`, `DMS_candidate`, `ER`, `GA`, `Gly` | Resolve double-membrane cristae, ribosome-studded RER, 40–90 nm intraluminal vesicles (ILVs) of MVBs, and δ-granule peripheral halos. |

---

## 2. Demarcation Membrane System (`DMS` vs `DMS_candidate`) & 4 Look-Alike Traps

### Defining Features of True `DMS`
1. **Labyrinthine smooth membrane network**: Interconnected, branching tubules and flattened smooth cisternae (**no attached ribosomes**) forming a cohesive cytoplasmic **domain** rather than isolated round bubbles.
2. **Spatial maturation trajectory**:
   - *Early / pre-DMS*: Focal, tightly intertwined smooth tubular clusters positioned **perinuclearly** or within **nuclear-lobe clefts**.
   - *Mature DMS*: Extensive, ramified labyrinth expanding across the cytoplasm to delineate prospective platelet territories.
3. **Plasma membrane continuity**: Restricted neck-like openings continuous with the outer cell surface (diagnostic when captured in section; absence on a single 2D slice does not rule out DMS, hence use `DMS_candidate`).
4. **Organelle neighborhood**: Frequently apposed to **Golgi complexes (`GA`)** (vesicular membrane delivery) and **ER cisternae** (close membrane contact sites).

### Decision Rule: `DMS` vs `DMS_candidate`
- **`DMS`**: Unmistakable extensive interconnected smooth tubular labyrinth (especially at `≥ 15,000×` or showing clear plasma-membrane continuity / unmistakable platelet-territory partitioning).
- **`DMS_candidate`**: Putative tubular/lucent membrane domain where 2D `5,000×` sectioning cannot verify 3D continuity or where localized dilated smooth tubules overlap in appearance with dilated ER/vesicle clusters. Always set `flags.needs_review = true`.

### 4 Common Misidentification Traps (Must Exclude!)
| Look-alike Structure | How to Distinguish from `DMS` |
| :--- | :--- |
| **Deep Nuclear Invagination** | Contains **nucleoplasm** bounded by a **double nuclear envelope** with peripheral **heterochromatin rim** along the inner membrane. |
| **Rough Endoplasmic Reticulum (`ER` / RER)** | Parallel, narrow elongated cisternae lined externally by regular electron-dense **ribosome dots**; lacks branching smooth labyrinthine continuity. |
| **Isolated Lucent Vacuoles (`V`)** | Discrete, round/oval single-membrane clear cavities separated by normal cytoplasm without interconnected tubular channels. |
| **Golgi Apparatus (`GA`)** | Compact, polarized stack of 3–6 curved parallel flattened cisternae (`cis` → `trans`) flanked by small uniform budding transport vesicles. |

---

## 3. Secretory Granule Continuum: `MVB` → `aGr` / `dGr` vs `Ly`

| Label | Typical Diameter (nm) | Ultrastructural Hallmarks | Common Pitfalls |
| :--- | :---: | :--- | :--- |
| **`MVB`** | `250–1,200` (med ~`520`) | Single-membrane vacuole containing **multiple 40–90 nm intraluminal vesicles (ILVs)**. **MVB I**: ILVs only in lucent lumen; **MVB II**: ILVs + emerging condensing electron-dense matrix. | Large autophagic cavities with amorphous debris; ensure outer limiting membrane is traced rather than only an inner dense core. |
| **`aGr`** (α-granule) | `180–500` (med ~`200`) | Round/oval, smooth single unit membrane, **homogeneous finely granular electron-dense proteinaceous matrix** (occasionally an eccentric condensed nucleoid). | Borderline `aGr` vs small `Ly` when fixation is dark; at `5,000×`, do not force-split. |
| **`dGr`** (δ-dense granule) | `120–320` | **Ultra-electron-dense compact core** (often jet-black due to polyphosphate/Ca²⁺/serotonin) typically surrounded by a **distinct electron-lucent peripheral halo** ("bull's-eye" profile) within a single membrane. | Dense `aGr` without a genuine clear halo; always verify on dual-panel VLM cards and keep `needs_review` on borderline diameters `> 280 nm`. |
| **`Ly`** (Lysosome / dense body) | `250–800` | **Heterogeneous electron density**, irregular contour, frequent **myelin-like multilamellar whorls**, membrane fragments, or mixed dense/lucent autophagic inclusions. | Distinguishable from `aGr` by internal heterogeneity and lamellar debris. |

---

## 4. Other Tracked Compartments

- **`Cyto`**: Main MK plasma membrane contour at low-mag; follow the cell body edge while excluding detached extracellular microvilli tips and neighboring cells.
- **`Nu`**: Nuclear envelope boundary; label disconnected nuclear lobes as separate `Nu` polygons so lobe count and total nuclear area are both quantified accurately.
- **`Mito`**: Double-membrane envelope + internal **cristae** + moderately electron-dense uniform matrix (`~180–850 nm`). Note that swollen/paler mitochondria across batches retain recognizable cristae folds despite lighter matrix intensity.
- **`V`**: Single-membrane electron-lucent vacuoles/vesicles (`~140–450 nm`) with empty/bright lumen and smooth contour.
- **`ER`**: Parallel cisternal stacks/sheets (`domain` polygon envelope), typically ribosome-studded (RER).
- **`GA`**: Polarized curved cisternal stack + flanking budding vesicles (`domain` polygon envelope).
- **`Gly`**: **Non-membrane-bound** clusters of jet-black glycogen β-particles (`15–30 nm`) or α-rosettes (`domain` polygon envelope); easily separated from `Gr` by lack of a limiting membrane and extreme local dark-dot variance.
