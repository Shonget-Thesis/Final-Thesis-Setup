"""Plain-language names for the prompt conditions the prototype offers (standard library only, shared with the mock).

The ids are the experiments' condition names (engine.OFFLINE_CONDITIONS). Background babble needs the DEMAND noise
recordings and is not offered here, so the page shows seven of the paper's eight conditions.
"""
CONDITIONS = [
    {"id": "clean", "label": "None", "detail": "The prompt as recorded"},
    {"id": "gauss25", "label": "Light hiss", "detail": "White noise at 25 dB"},
    {"id": "pink25", "label": "Light rumble", "detail": "Pink noise at 25 dB"},
    {"id": "hp25", "label": "Thin hiss", "detail": "High-pass noise at 25 dB"},
    {"id": "noisy15", "label": "Heavy hiss", "detail": "White noise at 15 dB"},
    {"id": "reverb03", "label": "Small-room echo", "detail": "Reverberation, 0.3 s"},
    {"id": "reverb09", "label": "Large-room echo", "detail": "Reverberation, 0.9 s"},
    {"id": "telephone", "label": "Phone line", "detail": "Telephone band"},
]
CONDITION_IDS = tuple(c["id"] for c in CONDITIONS)
