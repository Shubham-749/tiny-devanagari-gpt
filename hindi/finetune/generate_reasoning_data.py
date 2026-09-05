"""Generate Model H's (Hindi) synthetic comparative-reasoning finetune dataset.

Uses the shared templating engine in scripts/reasoning_gen_lib.py with Hindi-only
vocabulary (names, domain nouns, comparative words). No content here is shared
with the Nepali generator -- only the generation machinery is common.

Run from the repo root:
    python hindi/finetune/generate_reasoning_data.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.reasoning_gen_lib import Domain, LanguageReasoningConfig, build_dataset, write_dataset

# Common Hindi first names (Devanagari). ~20% held out entirely from training
# (see heldout_name_frac below) to test generalization to unseen entities.
NAMES = [
    "राम", "श्याम", "मोहन", "सोहन", "अनिल", "सुनील", "विकास", "राहुल", "अमित", "संजय",
    "राजेश", "दिनेश", "सुरेश", "महेश", "गणेश", "अजय", "विजय", "प्रकाश", "आकाश", "रोहित",
    "सीता", "गीता", "रीता", "अनु", "मीना", "सीमा", "पूजा", "सोनिया", "प्रिया", "काजल",
    "नेहा", "रेखा", "सुनीता", "ममता", "कविता", "स्वाति", "दीपा", "शालिनी", "अंजलि", "वंदना",
    "आर्यन", "कबीर", "ईशान", "करण", "नमन", "तनु", "इशिता", "जिया", "अवनी", "मायरा",
]

DOMAINS = [
    Domain("age", "की", "उम्र", "ज़्यादा", "कम", "सबसे बड़ा", "सबसे छोटा", "साल", (5, 90)),
    Domain("height", "की", "लंबाई", "ज़्यादा", "कम", "सबसे लंबा", "सबसे छोटा", "सेंटीमीटर", (90, 200)),
    Domain("weight", "का", "वज़न", "ज़्यादा", "कम", "सबसे भारी", "सबसे हल्का", "किलोग्राम", (10, 120)),
    Domain("price", "की", "कीमत", "ज़्यादा", "कम", "सबसे महंगा", "सबसे सस्ता", "रुपये", (10, 5000)),
    Domain("quantity", "की", "मात्रा", "ज़्यादा", "कम", "सबसे ज़्यादा", "सबसे कम", "इकाई", (1, 500)),
]

CONFIG = LanguageReasoningConfig(
    lang_name="hindi",
    names=NAMES,
    domains=DOMAINS,
    than_word="से",
    and_word="और",
    copula="है",
    question_who_bigger="कौन बड़ा है?",
    question_who_smaller="कौन छोटा है?",
    question_who_between="{0} और {1} में से कौन बड़ा है?",
    question_superlative_template="तीनों में {0} कौन है?",
    answer_equal="बराबर",
)

if __name__ == "__main__":
    dataset = build_dataset(CONFIG, n_train=6000, n_val=800, n_test_a=800, n_test_b=800, seed=42)
    out_dir = Path(__file__).resolve().parents[1] / "data" / "processed" / "reasoning"
    write_dataset(dataset, str(out_dir))
    print(f"Wrote Hindi reasoning dataset to {out_dir}")
    for k, v in dataset["stats"].items():
        print(f"  {k}: {v}")
