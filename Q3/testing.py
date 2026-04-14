"""
Quick test: send one example, print full prompt + model output.
Usage: python testing.py
Edit TEST_EXAMPLES below.
"""

from demos import DemoEngine, LABEL_TEMPLATES, get_guided_choices, postprocess_label
import gc

# ─── Edit this ───
TEST_EXAMPLES = [
    {"sentence": "Seven years old when the Germans invaded France in 1940, Isaac Sztrymfman was the only child of Polish-Jewish emigres who made a home in a Jewish neighborhood in Paris.",
    "em1": "Paris",
    "em2": "France",
    "label": "/location/administrative_division/country",},
     {"sentence": "The agency has long been concerned about the Arak reactor , which is being built in the desert southwest of Tehran , and has repeatedly asked Iran to abandon the project .",
      "em1": "Iran",
      "em2": "Tehran",
      "label": "/location/country/capital"},
    {"sentence": "The women 's bowling team from Sacred Heart University in Fairfield aims to prove it is the best in the nation at this week 's N.C.A.A. National Collegiate Bowling Championship in Orlando , Fla. .",
     "em1": "Fairfield",
     "em2": "Sacred Heart University",
     "label": "/location/location/contains"},
     {"sentence": "The remains of the Halat-Fidar bridge in Lebanon , on Aug. 4 , hours after Israeli airstrikes destroyed it and several other bridges along the main highway north of Beirut .",
      "em1": "Lebanon",
      "em2": "Beirut",
      "label": "/location/country/capital"},
    {"sentence": "The bodies of four women lying face down in several inches of water were discovered yesterday afternoon in a ditch near Atlantic City , the Atlantic County prosecutor 's office said .",
      "em1": "Atlantic County",
      "em2": "Atlantic City",
      "label": "/location/location/contains"},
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
        {"sentence": "Mr. Jennings 's official ABC biography notes , for example , that as a foreign correspondent , he was '' in Berlin in the 1960 's when the Berlin Wall was going up , '' and there again , as an anchor , '' in the 1990 's when it came down . ",
         "em1": "Berlin",
         "em2": "Berlin Wall",
         "label": "/location/location/contains"
        }
]


# ─── Build prompt ───
if __name__ == '__main__':
    engine = DemoEngine(lang="en", data_dir="sft_dataset", num_demos=9, golden_demos=4)

    all_messages = []
    all_choices = []
    all_choice_maps = []
    for ex in TEST_EXAMPLES:
        messages = engine.build_prompt(ex["sentence"], ex["em1"], ex["em2"])
        all_messages.append(messages)

        choices = get_guided_choices()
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

    # Single mode load, batched inference
    from infer import run_vllm
    raw_outputs = run_vllm(all_messages, "meta-llama/Meta-Llama-3.1-8B-Instruct", tensor_parallel=2)

    for ex, raw in zip(TEST_EXAMPLES, raw_outputs):
        parsed = postprocess_label(raw.strip(), ex["em1"], ex["em2"])
        expected = ex.get("label", "")
        print("\n" + "=" * 80)
        print(f"RAW OUTPUT: '{ex['em1']} {raw} {ex['em2']}'")
        print(f"PARSED:     {parsed}")
        print(f"EXPECTED:   {expected}")
        print(f"MATCH:      {'✓' if parsed == expected else '✗'}")
        print("=" * 80)
   