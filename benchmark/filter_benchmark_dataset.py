import json, os

INPUT_FILE = "./dataset/5_land_cover.json"
OUTPUT_FILE = "./dataset/filteredMK.json"


TARGET_WORDS = [
    # Gradinarstvo
    "tomato", "pepper", "cucumber", "bean", "pea", "cabbage",
    # Lozarstvo
    "grape", "vineyard", "vine",
    # Poljodelstvo
    "wheat", "corn", "maize", "barley", "sunflower", "tobacco",
    # Ovostarstvo
    "apple", "plum", "peach", "pear", "cherry"
]



def filter_dataset():
    if not os.path.exists(INPUT_FILE):
        print(f"{INPUT_FILE} does not exist")
        return

    with open(INPUT_FILE, "r") as f:
        data = json.load(f)

    filtered_data = []

    for item in data:
        text_to_search = item.get("question", "").lower()
        options = item.get("options", [])
        if options:
            text_to_search += " " + " ".join([str(v).lower() for v in options])

        if any(word in text_to_search for word in TARGET_WORDS):
            filtered_data.append(item)

    with open(OUTPUT_FILE, "w") as f:
        json.dump(filtered_data, f, indent=4, ensure_ascii=False)

    print("Filtered dataset succesufully")
    print(f"Total questions: {len(data)}")
    print(f"Macedonian questions: {len(filtered_data)}")
    print(f"Saved in {OUTPUT_FILE}")


if __name__ == "__main__":
    filter_dataset()






