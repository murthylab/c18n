"""Published physiology used as labels, and predictions tested (static: read from the literature, not computed)."""

# Literature labels of FAFB optic lobe types: (FAFB type, label, evidence, short citation).
# Evidence: "voltage" (voltage imaging or whole-cell recording), "calcium" (calcium imaging), "model" (passive
# models of EM morphology: the same kind of evidence as ours, left out of the validation). Labels: local,
# pooling, mixed (local calcium on shared voltage, a polarized relay, or a narrow receptive field from weights).
LABELS = [
    ("CT1", "local", "voltage", "Hao et al. 2026 (preprint); Meier & Borst 2019 (calcium)"),
    ("Dm9", "local", "voltage", "Hao et al. 2026 (preprint)"),
    ("LMa1", "local", "voltage", "Hao et al. 2026 (preprint)"),
    ("Dm13", "local", "calcium", "Currier & Clandinin 2025"),
    ("Pm09", "local", "calcium", "Currier & Clandinin 2025"),
    ("TmY16", "local", "calcium", "Currier & Clandinin 2025"),
    ("Tm1", "pooling", "voltage", "Yang et al. 2016"),
    ("Lawf2", "pooling", "voltage", "Tuthill et al. 2014"),
    ("T4a", "pooling", "voltage", "Gruntman et al. 2018; Groschner et al. 2022"),
    ("T4b", "pooling", "voltage", "Gruntman et al. 2018; Groschner et al. 2022"),
    ("T4c", "pooling", "voltage", "Gruntman et al. 2018; Groschner et al. 2022"),
    ("T4d", "pooling", "voltage", "Gruntman et al. 2018; Groschner et al. 2022"),
    ("T5a", "pooling", "voltage", "Wienecke et al. 2018"),
    ("T5b", "pooling", "voltage", "Wienecke et al. 2018"),
    ("T5c", "pooling", "voltage", "Wienecke et al. 2018"),
    ("T5d", "pooling", "voltage", "Wienecke et al. 2018"),
    ("Dm12", "pooling", "calcium", "Gür et al. 2024"),
    ("Pm02", "pooling", "calcium", "Currier & Clandinin 2025"),
    ("C2", "pooling", "calcium", "Henning et al. 2026"),
    ("C3", "pooling", "calcium", "Henning et al. 2026"),
    ("L1", "pooling", "calcium", "Clark et al. 2011"),
    ("Pm01", "pooling", "calcium", "Currier & Clandinin 2025"),
    ("Mi4", "pooling", "calcium", "Strother et al. 2018"),
    ("TmY9q__perp", "pooling", "calcium", "Currier & Clandinin 2025"),
    ("Dm3p", "pooling", "calcium", "Currier & Clandinin 2025; Seung 2024a"),
    ("Dm3q", "pooling", "calcium", "Currier & Clandinin 2025; Seung 2024a"),
    ("Dm3v", "pooling", "calcium", "Currier & Clandinin 2025; Seung 2024a"),
    ("Mi1", "mixed", "voltage", "Yang et al. 2016"),
    ("Tm3", "mixed", "voltage", "Yang et al. 2016"),
    ("Y3", "mixed", "voltage", "Hao et al. 2026 (preprint)"),
    ("LPi09", "mixed", "calcium", "Mauss et al. 2015; Ammer et al. 2023"),
    ("LPi11", "mixed", "calcium", "Mauss et al. 2015; Ammer et al. 2023"),
    ("Dm8a", "mixed", "calcium", "Karuppudurai et al. 2014; Li et al. 2021 (Dm8, not split; not the Janelia Dm8a/b)"),
    ("Dm8b", "mixed", "calcium", "Karuppudurai et al. 2014; Li et al. 2021 (Dm8, not split; not the Janelia Dm8a/b)"),
    ("Dm6", "mixed", "model", "Seung 2025 (preprint)"),
    ("Dm15", "pooling", "model", "Seung 2025 (preprint)"),
    ("Dm17", "local", "model", "Seung 2025 (preprint)"),
    ("LPi15", "local", "model", "Hao et al. 2026 (preprint)"),
    ("Sm27", "local", "model", "Hao et al. 2026 (preprint)"),
]  # fmt: skip
# Seung's normalization predictions (FAFB names), from the preprint (Seung 2024b). Pooling cells: the Dm types of
# its Figs 2-5 (ten spatial normalizers and Dm13); candidates: the types of its Fig. 6 (read from the figure).
SEUNG_POOL = [
    "Dm1",
    "Dm10",
    "Dm12",
    "Dm13",
    "Dm14",
    "Dm15",
    "Dm16",
    "Dm17",
    "Dm18",
    "Dm19",
    "Dm6",
]
SEUNG_CANDIDATES = [
    "Li14", "Li15", "Li16", "Li17", "Li18", "Li19", "Li20", "Li22", "Li25", "Li26", "Li29", "Li32",
    "LPi10", "LPi12", "LPi13", "Pm01", "Pm02", "Pm03", "Pm06", "Pm08", "Pm11", "Pm12",
    "Sm07", "Sm15", "Sm19", "Sm20", "Sm22", "Sm26", "Sm28", "Sm30", "Sm35", "Sm39",
]  # fmt: skip
