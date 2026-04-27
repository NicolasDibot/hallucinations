# Pré-enregistrement OSF — Hallucinations comme régimes paramétriques d'inférence prédictive hiérarchique

**Auteur** : N. Dibot
**Date de verrouillage** : 2026-04-27
**Tag git de référence** : `phase0-locked` (résoudre via `git show phase0-locked` après push)
**Document distinct** des analyses de calibration in-silico (A1–A4), qui sont *post-hoc* et explicitement non pré-enregistrées.

---

> **Distinction critique (clarification 2026-04-27 post-review)** :
>
> - **A1–A4 (in-silico calibration)** : analyses *post-hoc* du modèle déjà entraîné, exécutées après le verrouillage des paramètres. Elles servent de tests internes de cohérence (la structure paramétrique produit-elle des dissociations attendues ?), pas de prédictions pré-enregistrées au sens d'une registered report. Les résultats sont rapportés intégralement (positifs ET négatifs) au §7.31.
> - **B1–B4 (pré-enregistrement véritable)** : prédictions sur des **données non vues** par les auteurs au moment de ce verrouillage. Toute analyse préalable est interdite. C'est le vrai test falsificationniste du modèle.

---

## 1 — Cadre théorique

Hypothèse centrale : les hallucinations cliniques ne sont pas une anomalie architecturale mais des **régimes paramétriques d'inférence prédictive hiérarchique**, caractérisés par 4 leviers `(π_s, w_p, γ_pe, α_h)` distribués sur 6 niveaux V1→V2→V3→V4→TEO→TE. Six profils gelés a priori : `healthy`, `cbs`, `lewy`, `psychedelic`, `ketamine`, `schizophrenia` (`MPC_conv/model_hier_v3_xl.py:ALL_PROFILES_XL`).

## 2 — Calibrations in-silico A1–A4 (post-hoc, exécutées 2026-04-27)

Analyses internes du modèle. Script : [MPC_conv/predictions_a1_a4.py](../MPC_conv/predictions_a1_a4.py). Checkpoint : `hpc_v4c_multiteacher_dino_clip_teo_best.pt`. Imagenette val, 64 images, taille 64.

### A1 — Imposition de structure sur silhouettes ambiguës
- **Construit** : analog visuel de Powers 2017. Stimuli : silhouettes binaires bruitées générées synthétiquement (mélanges gaussiens à bas SNR).
- **Métrique** : index d'imposition de structure `S = TV(recon_profile) − TV(recon_healthy)` ; corrélation Spearman entre `S` et `w_p[TE]` à travers profils.
- **Critère pré-enregistré (in-silico)** : `ρ > 0.5`.
- **Résultat 2026-04-27** : `ρ = +0.26` (p = 0.62), **NON CONFIRMÉ**. CBS domine S (`+0.099`), pas Lewy/SCZ. Direction opposée à Powers. Lecture : la TV de la reconstruction sur silhouettes ambiguës est gouvernée par `α_h[V1]` (libération du gain homéostatique en V1, signature CBS), pas par `w_p[TE]`. Découverte du modèle à discuter dans le manuscrit.

### A2 — Mooney faces (Teufel 2015)
- **Statut** : DIFFÉRÉ (préparation des stimuli : CelebA-HQ binarisé). Critère : LPIPS(SCZ) ≤ LPIPS(healthy) − 0.03 sur ≥ 50 stimuli.

### A3 — SDT à seuil a priori (Cassidy 2018)
- **Construit** : tâche de détection avec cible faible (`target_strength=0.04`). Seuil de décision **fixé a priori** au point milieu entre les scores moyens healthy-présent et healthy-absent. Profile-independent.
- **Critère pré-enregistré (in-silico)** : Δd' (Lewy − healthy) ≤ −0.10 ET Δc ≤ −0.05.
- **Résultat 2026-04-27** : Lewy **strictement identique** à healthy (d' = +0.252, c = +0.042 dans les deux cas). Les hallucinations de Lewy ne se traduisent pas par un biais de critère détectable sur cette tâche. **CBS** en revanche : c = −1.04 (très libéral, FA = 0.83), critère le plus déplacé de tous les profils. **A3 NON CONFIRMÉ pour Lewy ; révèle un fort biais libéral en CBS, cohérent avec α_h[V1]**.

### A4 — Centroïde de perturbation hiérarchique
- **Construit** : pour chaque profil, calcul du centroïde de l'énergie de perturbation latente sur 6 niveaux : `centroid = Σ_l l · e_l / Σ_l e_l`, où `e_l = ||z_profile[l] − z_healthy[l]||² / ||z_healthy[l]||²`. Échelle continue V1=0 ↔ TE=5.
- **Critère pré-enregistré (in-silico)** : `centroid_lewy − centroid_cbs > 1.0`.
- **Résultat 2026-04-27** : centroid CBS = **0.22 (V1)**, centroid Lewy = **2.78 (V4)**, Δ = **+2.57** ≫ seuil 1.0. **CONFIRMÉ.** Ordre observé : CBS (0.22) < SCZ (1.46) < psyché (1.68) < ket (1.71) < Lewy (2.78). Contrôle layer-localisé : perturber un seul niveau d'un profil à la fois donne un centroïde qui suit globalement le niveau perturbé pour les niveaux bas/moyens (V1→0.07, V2→1.02, V3→1.90 pour CBS) mais sature autour de V3–V4 pour les perturbations TEO/TE (effet attendu : la dynamique top-down rétro-propage l'erreur vers les niveaux moyens).

### Bilan A1–A4

| Test | Résultat | Conformité critère pré-enregistré |
|---|---|---|
| A1 (Powers analog) | CBS domine, pas SCZ/Lewy | NON CONFIRMÉ (ρ = +0.26, p = 0.62) |
| A2 (Mooney) | Différé | — |
| A3 (Cassidy SDT) | Lewy ≡ healthy, CBS très libéral | NON CONFIRMÉ pour Lewy ; signature CBS forte |
| A4 (centroïde) | CBS (V1) ↔ Lewy (V4) | **CONFIRMÉ** (Δ = +2.57) |

**Lecture honnête** : 1 confirmation forte (A4) ; 2 réfutations partielles (A1, A3) qui révèlent que la phénoménologie HPC est gouvernée par `α_h[V1]` (CBS) plutôt que par `w_p[TE]` (Lewy/SCZ) sur les tâches de bas-niveau visuel. A4 reste l'argument layer-conditionnel attendu (Suzuki 2024). Les non-confirmations sont publiables et **renforcent** la falsifiabilité du cadre.

## 3 — Prédictions pré-enregistrées B1–B4 (données non vues)

Prédictions sur des datasets que les auteurs **n'ont pas vus** au 2026-04-27. Verrou par tag git `phase0-locked`. Toute analyse préalable est interdite.

### B1 — Vignando 2026 (vMMN, falsification minimale)
- **Donnée attendue** : EEG visuel mismatch negativity, ~40 sujets, paradigme déviant/standard, fenêtre 150–250 ms post-stimulus.
- **Prédiction** : la latence vMMN simulée par le modèle (intégrale de l'erreur de prédiction `eps_top` entre déviants et standards sur 150–250 ms) corrèle avec la latence vMMN empirique sujet-par-sujet à Pearson `r ≥ 0.30` (p < 0.05).
- **Critère de falsification** : `r < 0.10` ou direction opposée → modèle falsifié.
- **Profil testé** : Lewy (γ_pe ↓, w_p ↑) sans ajustement post-hoc.

### B2 — Light & coll. (schézophrénie, MMN/P3a, prospectif)
- **Donnée attendue** : EEG oddball auditif chez patients schézophréniques vs contrôles ; amplitudes MMN et P3a par sujet.
- **Prédiction** : profil `SCZ` (γ_pe ↓, π_s ↓) reproduit la réduction MMN ET P3a observée ; corrélation par sujet entre amplitudes simulées et empiriques `r ≥ 0.30`. Dissociation prédite vs B3 kétamine : MMN ET P3a réduits dans SCZ chronique, alors que B3 kétamine prédit P3a réduit > MMN.
- **Critère** : `r < 0.10` ou MMN non significativement réduit → falsifié.

### B3 — Diaconescu / Vollenweider (kétamine + psychédéliques, prospectif)
- **Donnée attendue** : EEG sous kétamine ET sous psychédéliques sérotoninergiques (psilocybine/LSD) chez sujets sains, même protocole oddball ou paradigme passif.
- **Prédiction principale (dissociation pharmacologique)** : profil `ketamine` (γ_pe ↓, w_p =1) prédit P3a réduit sélectivement, MMN partiellement préservé ; profil `psychedelic` (w_p ↓, γ_pe =1) prédit modulation 1/f ET aplatissement priors top-down sans effondrement de la PE locale. La double dissociation `ketamine vs psychedelic` sur l'axe `γ_pe vs w_p` doit être observable dans les contrastes EEG par condition.
- **Critère quantitatif** : corrélation par sujet ratio recon/dose `r ≥ 0.30` pour chaque condition ; double dissociation significative au niveau de groupe (interaction `condition × γ_pe-vs-w_p_signature`).
- **Critère de falsification** : `r < 0.10` dans une des deux conditions, OU absence de dissociation → falsifié.

### B4 — THINGS-EEG2 split inédit (sujets non-vus)
- **Donnée attendue** : split de validation sujets non-vus pendant l'entraînement.
- **Prédiction** : RSA Pearson v4c ≥ 0.07 (vs CORnet-S baseline ≈ 0.045).
- **Critère** : ρ < 0.04 → falsifié.

### B5 — Cohérence cross-modale Cleret↔Vignando (test de robustesse de calibration)
- **Donnée attendue** : EEG Vignando 2026 (B1) comparé aux prédictions sous **deux profils Lewy indépendamment calibrés** : `LEWY_VIGNANDO` (`π_s = 0,5 ; w_p = 2,0 ; γ_pe = 0,7`, calibré sur EEG antérieur Vignando 2024) et `LEWY_CLERET` (`π_s = 0,34 ; w_p = 1,16 ; γ_pe = 0,64`, calibré sur la psychophysique Cleret 2026, cf. v2 §6.5).
- **Prédiction principale** : les deux profils produisent des amplitudes MMN/P3a simulées **dans la même direction** (réduction MMN, réduction P3a) chez Lewy vs healthy. La corrélation par sujet entre amplitudes simulées-Vignando et simulées-Cleret doit être `r ≥ 0,5`.
- **Critère de falsification** : `r < 0,2` ou directions opposées entre les deux calibrations → incompatibilité inter-modale (psychophysique vs EEG) → limite structurelle du modèle à reporter dans v2 §9.5.

## 4 — Engagements méthodologiques

- Aucune modification des profils `ALL_PROFILES_XL` ni des checkpoints après cette date (verrou git tag `phase0-locked`).
- Les trois jeux de données B1 (Vignando), B2 (Light), B3 (Diaconescu/Vollenweider) sont **négociés, accords obtenus, livraison attendue sous ~2 semaines** au 2026-04-27 — mais **non encore reçus et non encore analysés**. Toute analyse préalable de ces données par les auteurs est interdite jusqu'à dépôt formel public sur OSF, qui doit précéder la réception effective.
- Tous les scripts d'analyse versionnés ; tout changement git-tracé.
- Résultats négatifs (A1, A3 in-silico ; B1–B4 si négatifs) **publiés**, pas masqués.
- **Règle de soumission Nature Neuroscience** : 3/3 confirmations B1–B3 → cible primaire maintenue ; 2/3 → rétractation vers eLife ; 1/3 → rétractation vers PLoS Comp Biol ; 0/3 → publication des résultats négatifs (Cortex / Registered Report).
- Si A1 et A3 in-silico sont retravaillés avant la soumission (ex. nouveaux stimuli), les versions actuelles restent dans le supplementary comme témoin d'historique.

## 5 — Liens

- Rapport unifié : [rapport_unifie_hallucinations_v2.md](rapport_unifie_hallucinations_v2.md), §§6.5–6.7 (calibration Cleret) et §§7.27–7.32 (in-silico A1–A4).
- Scripts phase 0 : [phenomenology_v3xl.py](../MPC_conv/figures/phenomenology_v3xl.py) · [parametric_consistency.py](../MPC_conv/figures/parametric_consistency.py) · [teacher_ablation_v4c.py](../MPC_conv/teacher_ablation_v4c.py) · [predictions_a1_a4.py](../MPC_conv/predictions_a1_a4.py).
- Script de test pré-enregistré B1–B5 (gelé au tag `preregistration-locked-2026-04-27`) : [scripts/test_B1_B5_predictions.py](../scripts/test_B1_B5_predictions.py).
- Résultats : `results/{phenomenology_v3xl,parametric_consistency,teacher_ablation_v4c,predictions_a1_a4}/`.
- **Miroir public auditable** : <https://github.com/NicolasDibot/hallucinations> (contient cette préregistration + scripts d'analyse B1–B5 ; tag `preregistration-locked-2026-04-27`).
- **Dépôt OSF** : DOI à renseigner après création manuelle du projet (cf. §6).

## 6 — Dépôt OSF (checklist opérationnelle, à exécuter avant réception des données)

1. Créer un projet OSF « Hallucinations as parametric regimes of hierarchical predictive inference » sur <https://osf.io/>.
2. Choisir le template *Pre-Registration* (Standard) ; cocher *embargo* si souhaité jusqu'à acceptation manuscrit.
3. Uploader ce fichier `preregistration_osf.md` (version FR + EN).
4. Lier le commit GitHub public : <https://github.com/NicolasDibot/hallucinations/tree/preregistration-locked-2026-04-27>.
5. Enregistrer (registration finale = irréversible). Récupérer le **DOI OSF** (format `10.17605/OSF.IO/XXXXX`).
6. Reporter le DOI ici (§5 « Liens ») ET dans v2 Chap. 9 §9.1.
7. Tagger localement `git tag -s osf-deposited-YYYY-MM-DD -m "OSF DOI: ..."` après injection du DOI.

**Aucune donnée B1–B3 ne doit être regardée avant que l'étape 5 soit exécutée.**

---

# OSF Pre-Registration — English version

**Author**: N. Dibot · **Lock date**: 2026-04-27 · **Reference git tag**: `phase0-locked`.

## 1 — Theoretical framework

Clinical hallucinations as parametric regimes of hierarchical predictive inference, characterized by 4 levers `(π_s, w_p, γ_pe, α_h)` across 6 levels V1→TE. Six a-priori frozen profiles in `MPC_conv/model_hier_v3_xl.py:ALL_PROFILES_XL`.

## 2 — In-silico calibration A1–A4 (post-hoc, executed 2026-04-27)

Internal model checks; **NOT** registered behavioral predictions.

| ID | Test | Pre-registered in-silico criterion | 2026-04-27 result | Status |
|---|---|---|---|---|
| A1 | Powers analog (ambiguous silhouettes) | ρ(S, w_p[TE]) > 0.5 | ρ = +0.26 (p = 0.62) | NOT CONFIRMED — CBS dominates |
| A2 | Teufel 2015 Mooney | LPIPS gain ≥ 0.03 | stimuli pending | DEFERRED |
| A3 | Cassidy 2018 SDT (a-priori threshold) | Δd' ≤ −0.10 AND Δc ≤ −0.05 | Lewy ≡ healthy ; CBS c = −1.04 | NOT CONFIRMED for Lewy ; strong CBS bias |
| A4 | Layer centroid (Suzuki 2024 analog) | centroid_Lewy − centroid_CBS > 1.0 | +2.57 (CBS=V1, Lewy=V4) | **CONFIRMED** |

**Bilan**: 1 confirmed (A4), 2 not-confirmed but informative (A1, A3 reveal that low-level visual phenomenology is governed by α_h[V1] — the CBS axis — not by w_p[TE]), 1 deferred (A2). Negative results are reported in full.

## 3 — Pre-registered prospective predictions B1–B4

| ID | Dataset | Hypothesis | Falsification threshold |
|---|---|---|---|
| B1 | Vignando 2026 vMMN (PD-HV vs PD-noHV) | per-subject latency r ≥ 0.30 | r < 0.10 → FALSIFIED |
| B2 | Light & coll. SCZ MMN/P3a | per-subject amp. r ≥ 0.30, MMN+P3a both reduced | r < 0.10 or MMN preserved |
| B3 | Diaconescu / Vollenweider ketamine + psychedelics | per-subject recon-vs-dose r ≥ 0.30 + double dissociation γ_pe vs w_p | r < 0.10 in either arm OR no dissociation |
| B4 | THINGS-EEG2 unseen split | RSA ρ ≥ 0.07 | ρ < 0.04 |

## 4 — Commitments

- Profiles and checkpoints frozen at lock date (git tag `phase0-locked`).
- B1 (Vignando), B2 (Light), B3 (Diaconescu/Vollenweider) datasets **negotiated, agreements obtained, delivery expected within ~2 weeks** as of 2026-04-27 — but **not yet received, not yet analysed**. Public OSF deposit must precede actual data reception.
- All analysis scripts version-controlled; all changes git-tracked.
- Negative results reported, not hidden.
- **Submission rule**: 3/3 B1–B3 confirmations → Nature Neuroscience primary; 2/3 → retract to eLife; 1/3 → retract to PLoS Comp Biol; 0/3 → publish negative result (Cortex / Registered Report).
