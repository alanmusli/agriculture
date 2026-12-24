"""Assigns every manual to one set, by topic. Run from the project root; writes split.json."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
# Prefixes of file names. A topic's manuals never appear in two sets.
TEST = {
 "pumpkins and melons": ["23204219787", "Odgleduvanje-i-skladiranje-na-tikva", "Odgleduvanje-na-tikvicki", "Nega-na-lubenica"],
 "eggplant": ["23204022738", "Odgleduvanje-na-modar"],
 "berries": ["Aronija", "Borovnica", "odgleduvanje-na-kapini", "Odgleduvanje-na-jagoda"],
 "leafy, root and other vegetables": ["23203835178", "27132456279", "БЛИТВА", "aisberg", "nacini-na-sobiranje", "Boranija"],
 "potato": ["2211346451", "Plamenica_na_kompir", "Nega_na_kompir"],
 "onion": ["1316112212", "2211258389"],
 "plum": ["13161347708"],
 "kiwifruit": ["Rezidba_na_aktinidija"],
}
TUNE = {
 "cucumber": ["Odglleduvanje_na_krastavica", "odgleduvanje_na_kornishoni"],
 "tomato": ["Bumbari", "Nega-i-berba-na-domati", "Nega_na_domati"],
 "pepper": ["Nega-na-piperkata", "Cuvanje-na-organska-piperka", "nega-i-berba-na-kurtovska"],
 "fodder pea": ["odgleduvanje_proleten"],
 "cabbage": ["Mamestra"],
}
TRAIN = {
 "wine": ["2713125578", "Globalno"],
 "greenhouses and seedlings": ["plastenici", "priprema_na_topi", "kontejnersko", "rasad-vo", "Podgotovki_vo", "Расадување-и-нега"],
 "general vegetable practice": ["Prednosti_plodored", "integralna_zastita", "Fitosanitarni", "Gubrenje-so-azotni"],
 "general fruit practice": ["integralno-proizvodstvo", "ulogata-na-ovosjeto", "24113510295"],
 "vineyard climate and support": ["Vlijanieto", "Postavuvanje_potporna"],
}
def main():
    level5 = {d["source_pdf"] for d in json.load(open(f"{ROOT}/benchmark/dataset/level5.json", encoding="utf-8"))}
    files = [r["file"] for r in json.load(open(f"{ROOT}/data/ingest/ocr/report.json", encoding="utf-8"))]
    out = {}
    for name, groups in (("test", TEST), ("tune", TUNE), ("train", TRAIN)):
        for topic, prefixes in groups.items():
            for p in prefixes:
                hit = [f for f in files if f.startswith(p)]
                assert len(hit) == 1, (p, hit)
                assert hit[0] not in out and hit[0] not in level5, hit
                out[hit[0]] = {"set": name, "topic": topic}
    for f in files:
        if f in level5: out[f] = {"set": "level5", "topic": "used by the 35 Level 5 scenarios"}
        elif f not in out: out[f] = {"set": "excluded", "topic": "too close to a test, tuning or Level 5 topic to train on"}
    json.dump(out, open(f"{HERE}/split.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    sets = [v["set"] for v in out.values()]; print({s: sets.count(s) for s in ("test", "tune", "train", "level5", "excluded")})
if __name__ == "__main__": main()
