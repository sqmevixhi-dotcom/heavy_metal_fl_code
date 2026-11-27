"""Simulator and training configuration.

Every number the generator uses is defined here, so this file is the source of
Supplementary Table S1 (export it with `python run_experiments.py table-s1`).

Feature order (28 features):
  demographics (2), exposure history (7), symptoms and signs (10), laboratory values (9).
"""

METALS = ["Pb", "As", "Hg", "Cd"]

DEMOGRAPHICS = ["age", "sex_male"]
EXPOSURE = ["occupational_metal_work", "tube_well_water", "fish_meals_per_week",
            "traditional_medicine", "kohl_cosmetic_use", "smoking", "residence_near_industry"]
SYMPTOMS = ["abdominal_colic", "constipation", "peripheral_neuropathy", "tremor",
            "cognitive_complaint", "headache_fatigue", "skin_hyperpigmentation",
            "palmar_keratosis", "gingival_line", "bone_pain"]
LABS = ["haemoglobin", "mcv", "basophilic_stippling", "log_zpp", "creatinine",
        "log_urine_b2m", "urine_protein", "alt", "systolic_bp"]
FEATURES = DEMOGRAPHICS + EXPOSURE + SYMPTOMS + LABS
assert len(FEATURES) == 28

# The three specialised tests removed in the low-resource sensitivity scenario.
SPECIALISED_TESTS = ["basophilic_stippling", "log_zpp", "log_urine_b2m"]

# ---------------------------------------------------------------- exposure model
# Exposure intensity s (multiple of the clinical action level): ln s ~ N(mu, sd^2)
EXPOSURE_LOGNORMAL = {"mu": 0.3, "sd": 0.7}
# Risk tier: t=0 if unexposed or s<1; t=1 if 1<=s<2.5; t=2 if s>=2.5
TIER_CUTS = (1.0, 2.5)

# ---------------------------------------------------------------- institutions
# p_exposed: probability that a patient has any metal exposure (before the s>=1 cut).
# Expected prevalence of t>=1 = p_exposed * P(s>=1) = p_exposed * 0.666.
# metal_mix: probabilities of Pb, As, Hg, Cd among exposed patients (one metal per patient).
# history_base: base rate of each exposure-history item in this site's population
#   (fish_meals_per_week is a Poisson mean).
# lab_offset: fixed laboratory calibration offsets (added to every patient at the site).
SITES = {
    "H1": dict(name="Industrial", n=3000, age=(18, 70), p_exposed=0.38,
               metal_mix=[0.55, 0.05, 0.05, 0.35],
               history_base=dict(occupational_metal_work=0.30, tube_well_water=0.10, fish_meals_per_week=1.0,
                                 traditional_medicine=0.08, kohl_cosmetic_use=0.05, smoking=0.35,
                                 residence_near_industry=0.45),
               lab_offset=dict(haemoglobin=-0.3, creatinine=0.05, log_zpp=0.10)),
    "H2": dict(name="Groundwater-As", n=2500, age=(18, 80), p_exposed=0.40,
               metal_mix=[0.08, 0.80, 0.04, 0.08],
               history_base=dict(occupational_metal_work=0.05, tube_well_water=0.55, fish_meals_per_week=1.5,
                                 traditional_medicine=0.12, kohl_cosmetic_use=0.08, smoking=0.25,
                                 residence_near_industry=0.08),
               lab_offset=dict(haemoglobin=-0.6, creatinine=-0.05, log_zpp=0.0)),
    "H3": dict(name="Coastal", n=2000, age=(18, 80), p_exposed=0.32,
               metal_mix=[0.10, 0.05, 0.80, 0.05],
               history_base=dict(occupational_metal_work=0.06, tube_well_water=0.08, fish_meals_per_week=4.0,
                                 traditional_medicine=0.10, kohl_cosmetic_use=0.05, smoking=0.25,
                                 residence_near_industry=0.10),
               lab_offset=dict(haemoglobin=0.2, creatinine=0.10, log_zpp=-0.10)),
    "H4": dict(name="Paediatric", n=1500, age=(1, 14), p_exposed=0.30,
               metal_mix=[0.85, 0.05, 0.05, 0.05],
               history_base=dict(occupational_metal_work=0.0, tube_well_water=0.15, fish_meals_per_week=1.0,
                                 traditional_medicine=0.20, kohl_cosmetic_use=0.30, smoking=0.0,
                                 residence_near_industry=0.15),
               lab_offset=dict(haemoglobin=-0.4, creatinine=-0.30, log_zpp=0.15)),
    "H5": dict(name="Urban tertiary", n=4000, age=(18, 85), p_exposed=0.12,
               metal_mix=[0.35, 0.20, 0.25, 0.20],
               history_base=dict(occupational_metal_work=0.05, tube_well_water=0.05, fish_meals_per_week=1.5,
                                 traditional_medicine=0.08, kohl_cosmetic_use=0.05, smoking=0.20,
                                 residence_near_industry=0.10),
               lab_offset=dict(haemoglobin=0.0, creatinine=0.0, log_zpp=0.0)),
}

# Extra probability (absolute, added to the base rate) that an exposed patient reports an
# exposure-history item, by metal. fish_meals_per_week: added to the Poisson mean.
HISTORY_BOOST = {
    "Pb": dict(occupational_metal_work=0.25, traditional_medicine=0.15, kohl_cosmetic_use=0.20,
               residence_near_industry=0.20),
    "As": dict(tube_well_water=0.35, traditional_medicine=0.05),
    "Hg": dict(fish_meals_per_week=3.0, traditional_medicine=0.10),
    "Cd": dict(occupational_metal_work=0.25, smoking=0.20, residence_near_industry=0.20),
}

# ---------------------------------------------------------------- symptoms
# Background prevalence of each symptom in unexposed patients.
SYMPTOM_BACKGROUND = dict(abdominal_colic=0.08, constipation=0.12, peripheral_neuropathy=0.05,
                          tremor=0.04, cognitive_complaint=0.08, headache_fatigue=0.25,
                          skin_hyperpigmentation=0.04, palmar_keratosis=0.02, gingival_line=0.02,
                          bone_pain=0.08)
# Log-odds increase per unit ln(1+s), by metal.
SYMPTOM_EFFECT = {
    "Pb": dict(abdominal_colic=1.6, constipation=1.0, peripheral_neuropathy=0.8, cognitive_complaint=1.2,
               headache_fatigue=0.8, gingival_line=1.5),
    "As": dict(peripheral_neuropathy=1.4, skin_hyperpigmentation=2.0, palmar_keratosis=2.2,
               headache_fatigue=0.5, abdominal_colic=0.4),
    "Hg": dict(tremor=2.0, cognitive_complaint=1.2, peripheral_neuropathy=0.6, headache_fatigue=0.6,
               gingival_line=0.8),
    "Cd": dict(bone_pain=1.8, headache_fatigue=0.5, constipation=0.3),
}

# ---------------------------------------------------------------- laboratory values
# Unexposed distribution: mean and SD (adults); paediatric means in LAB_PAED_MEAN.
LAB_BASE = dict(haemoglobin=(13.5, 1.4), mcv=(88.0, 5.0), basophilic_stippling=(0.0, 0.0),
                log_zpp=(3.3, 0.35), creatinine=(0.9, 0.2), log_urine_b2m=(-1.6, 0.6),
                urine_protein=(0.10, 0.06), alt=(28.0, 10.0), systolic_bp=(124.0, 14.0))
LAB_PAED_MEAN = dict(haemoglobin=12.2, mcv=80.0, creatinine=0.45, systolic_bp=102.0)
# Background probability of basophilic stippling (binary feature) in unexposed patients.
STIPPLING_BACKGROUND = 0.03
# Shift per unit ln(1+s), by metal (in the lab's own units; stippling: log-odds).
LAB_EFFECT = {
    "Pb": dict(haemoglobin=-1.4, mcv=-5.0, basophilic_stippling=2.2, log_zpp=0.9, systolic_bp=4.0,
               creatinine=0.08),
    "As": dict(alt=22.0, haemoglobin=-0.4, urine_protein=0.03),
    "Hg": dict(urine_protein=0.25, creatinine=0.20, alt=4.0),
    "Cd": dict(log_urine_b2m=1.6, urine_protein=0.12, creatinine=0.10),
}

# ---------------------------------------------------------------- sensitivity scenarios (Table 4)
SCENARIOS = {
    "base": {},
    "symptom_bg_x0.5": {"symptom_bg_scale": 0.5},
    "symptom_bg_x2": {"symptom_bg_scale": 2.0},
    "effects_minus50": {"effect_scale": 0.5},
    "lab_offsets_removed": {"lab_offset_scale": 0.0},
    "lab_offsets_x2": {"lab_offset_scale": 2.0},
    "no_specialised_tests": {"drop_features": SPECIALISED_TESTS},
}

# ---------------------------------------------------------------- training
TRAIN = dict(
    hidden=(64, 32), lam=1.0, weight_decay=1e-4, lr=1e-3, batch=64,
    rounds=80, local_epochs=1, mu=0.01,
    local_max_epochs=100, local_patience=10,           # local-only and centralised MLPs
    pers_epochs=5, pers_lr=5e-4,                        # personalised heads
    temp_grid=(0.5, 3.0, 0.05),                         # 51 values
    gbdt_iter=300,
    split=(0.70, 0.15, 0.15),
)
