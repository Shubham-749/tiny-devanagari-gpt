"""Generate Model L's (Nepali) synthetic comparative-reasoning finetune dataset.

Uses the shared templating engine in scripts/reasoning_gen_lib.py with Nepali-only
vocabulary (names, domain nouns, comparative words). No content here is shared
with the Hindi generator -- only the generation machinery is common.

Run from the repo root:
    python nepali/finetune/generate_reasoning_data.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.reasoning_gen_lib import Domain, LanguageReasoningConfig, build_dataset, write_dataset

# Common Nepali first names (Devanagari). ~20% held out entirely from training
# (see heldout_name_frac below) to test generalization to unseen entities.
NAMES = [
    "विष्णु", "कृष्ण", "हरि", "गोपाल", "रमेश", "दिपेश", "सागर", "विकास", "विनोद", "रोशन",
    "बिक्रम", "युवराज", "मिलन", "राजन", "सुमन", "सुनिल", "प्रकाश", "पदम", "भीम", "शिव",
    "गणेश", "नबिन", "बिनोद", "कमल", "देवी", "गंगा", "लक्ष्मी", "सरला", "निर्मला", "बिमला",
    "सुनिता", "अनिता", "सबिना", "मनीषा", "किरण", "पुजा", "सरिता", "सुजाता", "प्रतिमा", "सन्ध्या",
    "सबित्री", "सुशीला", "कुमारी", "अनिशा", "रबिन", "दिपक", "यमुना", "सिता", "गीता", "माया",
]

DOMAINS = [
    Domain("age", "को", "उमेर", "बढी", "कम", "सबैभन्दा ठूलो", "सबैभन्दा सानो", "वर्ष", (5, 90)),
    Domain("height", "को", "उचाइ", "बढी", "कम", "सबैभन्दा अग्लो", "सबैभन्दा होचो", "सेन्टिमिटर", (90, 200)),
    Domain("weight", "को", "तौल", "बढी", "कम", "सबैभन्दा गह्रौं", "सबैभन्दा हल्का", "किलोग्राम", (10, 120)),
    Domain("price", "को", "मूल्य", "बढी", "कम", "सबैभन्दा महँगो", "सबैभन्दा सस्तो", "रुपैयाँ", (10, 5000)),
    Domain("quantity", "को", "परिमाण", "बढी", "कम", "सबैभन्दा बढी", "सबैभन्दा कम", "इकाइ", (1, 500)),
]

CONFIG = LanguageReasoningConfig(
    lang_name="nepali",
    names=NAMES,
    domains=DOMAINS,
    than_word="भन्दा",
    and_word="र",
    copula="छ",
    attach_possessive=True,
    question_who_bigger="को ठूलो छ?",
    question_who_smaller="को सानो छ?",
    question_who_between="{0} र {1} मध्ये को ठूलो छ?",
    question_superlative_template="तीनैमध्ये {0} को हो?",
    answer_equal="बराबर",
)

if __name__ == "__main__":
    dataset = build_dataset(CONFIG, n_train=6000, n_val=800, n_test_a=800, n_test_b=800, seed=42)
    out_dir = Path(__file__).resolve().parents[1] / "data" / "processed" / "reasoning"
    write_dataset(dataset, str(out_dir))
    print(f"Wrote Nepali reasoning dataset to {out_dir}")
    for k, v in dataset["stats"].items():
        print(f"  {k}: {v}")
