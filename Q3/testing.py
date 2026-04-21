"""
Quick test: send one example, print full prompt + model output.
Usage: python testing.py
Edit TEST_EXAMPLES below.
"""

import argparse

from demos import DemoEngine, LABEL_TEMPLATES, get_guided_choices, postprocess_label
import gc
#generate
# ─── Edit this ───
TEST_EXAMPLES = [
    {"sentence": "Seven years old when the Germans invaded France in 1940, Isaac Sztrymfman was the only child of Polish-Jewish emigres who made a home in a Jewish neighborhood in Paris.",
    "em1": "Paris",
    "em2": "France",
    "label": "/location/administrative_division/country",},
    {"sentence": "It is always amazing to see , as this exhibition once more demonstrates , the extent to which Dali absorbed Surrealism 's tenets while still in Spain , reading Freud word for word , devouring special magazines and catalogs from Paris and also studying firsthand the work of the original Surrealist , Hieronymus Bosch , which he saw at the Prado while studying art in Madrid .",
     "em1": "Spain",
     "em2": "Madrid",
     "label": "/location/country/capital"},
    {"sentence": "Mr. Barlow wrote by e-mail , referring to Mr. Brin , Mr. Page and Eric E. Schmidt , Google 's chief executive . ",
      "em1": "Eric E. Schmidt",
      "em2": "Google",
      "label": "/business/company_shareholder/major_shareholder_of"},
    {"sentence": "Should Turkey face eastward , toward its Muslim neighbors , or westward , toward Europe ?",
     "em1": "Europe",
     "em2": "Turkey",
     "label": "/location/location/contains"},
        {"sentence" :" But in the post-post-cold war , Europe can't unite on anything -- even on an energy policy -- so it is being pushed around by Russia .",
     "em1"  : "Europe",
      "em2"  : "Russia",
      "label" : "/location/location/contains",
      },{
      "sentence" : " In good-naturedly dodging the question , Mr. Bush noted that he himself had failed to carry Connecticut twice , despite having been born in New Haven in 1946 .",
      "em1"  : "Connecticut",
      "em2"  : "New Haven",
      "label" : "/location/location/contains"
      },

    #   {"sentence": "If Bill Gates had to worry about health insurance would he have started Microsoft?",
    #    "em1": "Bill Gates",
    #    "em2": "Microsoft",
    #    "label": "/business/person/company"},
    #    {"sentence": "The document , details of which were broadcast Wednesday night on BBC television , was quoted as saying that indirectly , Pakistan , through the security agency , '' has been supporting terrorism and extremism , whether in London on 7 , '' the date when suicide bombers attacked three subway trains and a double-decker bus last year , or in Afghanistan or Iraq . ",
    #   "em1": "BBC",
    #   "em2": "London",
    #   "label": "/business/company/place_founded"},
      {"sentence": "Brokers in Hong Kong and New York entertain themselves by predicting the year in which China 's gross domestic product will outstrip that of the United States .",
       "em1": "Hong Kong",
       "em2": "China",
       "label": "/location/administrative_division/country"},
      {"sentence": "What China might do with all its U.S. T-bills in the event of a clash over Taiwan is a total wild card that we have put in Beijing 's hands .",
       "em1": "China",
       "em2": "Beijing",
       "label": "/location/location/contains"},
      {"sentence": "What China might do with all its U.S. T-bills in the event of a clash over Taiwan is a total wild card that we have put in Beijing 's hands .",
       "em1": "Taiwan",
       "em2": "China",
       "label": "/location/administrative_division/country"},
       {"sentence": "Jason Rhoades , the Los Angeles sculptor who garnered international renown for his audacious , wildly diversified , morally provocative installations , died suddenly on Tuesday after being taken ill at his home .",
        "em1": "Jason Rhoades",
        "em2": "Los Angeles",
        "label": "/people/deceased_person/place_of_death"},
         {"sentence" :" Hedican and Yamaguchi , who had been dating for years at the time , married not long afterward and have settled in Raleigh , N.C. Hedican , a defenseman for the Carolina Hurricanes , is preparing for another run in the Stanley Cup playoffs as Yamaguchi continues the slow process of regaining her form after giving birth to their second daughter in November .",
       "em1"  : "Raleigh",
      "em2"  : "Carolina Hurricanes",
      "true" : "/sports/sports_team_location/teams",
      "pred" : "/location/location/contains",},
     {"sentence" :" Although the Los Angeles Angels , the Dodgers and the Houston Astros pursued Tejada -- and Houston even talked about trading pitcher Roy Oswalt -- the Orioles felt the offers were inadequate .",
      "em1"  : "Houston",
     " em2"  : "Houston Astros",
      "true" : "/sports/sports_team_location/teams",
      "pred" : "/location/location/contains,"}
        {"sentence": "Mr. Jennings 's official ABC biography notes , for example , that as a foreign correspondent , he was '' in Berlin in the 1960 's when the Berlin Wall was going up , '' and there again , as an anchor , '' in the 1990 's when it came down . ",
         "em1": "Berlin",
         "em2": "Berlin Wall",
         "label": "/location/location/contains"
        }
]


# ─── Build prompt ───
if __name__ == '__main__':
    engine = DemoEngine(lang="en", data_dir="sft_dataset", num_demos=9, golden_demos=4)
    parser= argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="meta-llama/Meta-Llama-3.1-8B-Instruct")
    args = parser.parse_args()
    all_messages = []
    all_choices = []
    all_choice_maps = []
    for ex in TEST_EXAMPLES:
        messages = engine.build_prompt(ex["sentence"], ex["em1"], ex["em2"])
        all_messages.append(messages)

        choices = get_guided_choices()
        all_choices.append(choices)
        all_choice_maps.append({
            t.format(s=ex["em1"], o=ex["em2"]): k
            for k, t in LABEL_TEMPLATES.items()
        })

        print("=" * 80)
        print("FULL PROMPT")
        print("=" * 80)
        for msg in messages:
            print(f"\n[{msg['role']}]")
            print(msg["content"])
        print("\n" + "=" * 80)
        print(f"EXPECTED: {ex['label']}")
        print("=" * 80)

    engine.free_index()
    del engine
    gc.collect()

    # Single model load, batched inference
    from infer import run_vllm
    raw_outputs = run_vllm(all_messages, all_choices, args.model_name)

    for ex, raw, choice_map in zip(TEST_EXAMPLES, raw_outputs, all_choice_maps):
        parsed = choice_map.get(raw.strip(), "NA")
        parsed = postprocess_label(parsed, ex["em1"], ex["em2"])
        expected = ex.get("label", "")
        print("\n" + "=" * 80)
        print(f"RAW OUTPUT: '{raw}'")
        print(f"PARSED:     {parsed}")
        print(f"EXPECTED:   {expected}")
        print(f"MATCH:      {'✓' if parsed == expected else '✗'}")
        print("=" * 80)
   