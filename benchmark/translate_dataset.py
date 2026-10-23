import os, json
from deep_translator import GoogleTranslator
from concurrent.futures import ThreadPoolExecutor

INPUT_FILE = "./dataset/filteredMK.json"
OUTPUT_FILE = "./dataset/AgriBench_MK_Final.json"


def translate_record(record):
    try:
        translator = GoogleTranslator(source='en', target='mk')
        original_question = record.get("question", "")
        if original_question:
            record["question_mk"] = translator.translate(original_question)

        original_options = record.get("options", [])
        if original_options:
            translated_options = [translator.translate(opt) for opt in original_options]
            record["options_mk"] = translated_options

        return record
    except Exception as e:
        print(f"Se sluci greska {e}")
        return record


def main():
    print(f"Loading the {INPUT_FILE} ... ")
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print("Starting the translation in MK")

    translated_data = []
    with ThreadPoolExecutor(max_workers=10) as executor:
        results = executor.map(translate_record, data)
        for idx, result in enumerate(results):
            translated_data.append(result)
            if idx % 100 == 0:
                print(f" Translated {idx}/{len(data)} questions")

    print("Saving the translated data")
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(translated_data, f, ensure_ascii=False, indent=4)

    print(f"Succesfully translated data, {len(data)} questions")


if __name__ == "__main__":
    main()
