import os, re, requests
from datetime import datetime
from typing import List, Dict
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from core.config import OLLAMA_BASE_URL, llm_options


class ContextBuilder:
    def __init__(self, llm_model: str = "shennong_agri", base_url: str = None):
        url = base_url if base_url else OLLAMA_BASE_URL
        self.llm = OllamaLLM(model=llm_model, temperature=0.3, num_predict=1024, base_url=url, **llm_options())
        self.prompt_template = PromptTemplate(
            template="""Ти си експертски земјоделски советник (Shennong-Agri).
        Твојата задача е да му дадеш прецизен, стручен и љубезен одговор на земјоделецот.

        ПРАВИЛА:
        1. Користи ги ИСКЛУЧИВО информациите од [БАЗАТА НА ЗНАЕЊЕ] за да одговориш на прашањето.
        2. Ако во базата нема одговор, не измислувај! Кажи: "Според достапните прирачници, немам прецизна информација за ова."
        3. Земи ги предвид [ЖИВИТЕ ПОДАТОЦИ] (време, почва) ако се релевантни за советот (на пр. ако се прашува за наводнување или сеидба).
        4. На крајот од одговорот, кратко наведи ги изворите што си ги користел.

        =========================================
        [ЖИВИ ПОДАТОЦИ (Надворешни API / Локација)]
        {live_data}
        =========================================
        [БАЗА НА ЗНАЕЊЕ (Релевантни документи)]
        {knowledge_base}
        =========================================
        [ПРЕТХОДЕН РАЗГОВОР (само за контекст)]
        {history}
        =========================================

        ПРАШАЊЕ ОД ЗЕМЈОДЕЛЕЦОТ: {query}

        ТВОЈОТ СТРУЧЕН ОДГОВОР:""",
            #input_variables=["live_data", "knowledge_base", "query"]
            input_variables=["live_data", "knowledge_base", "history", "query"] #dodadeno
        )
        # Used when no documents are passed in (no-RAG baseline in the benchmarks; the app
        # currently returns early before reaching the context builder when nothing is retrieved).
        self.no_kb_prompt_template = PromptTemplate(
            template="""Ти си експертски земјоделски советник (Shennong-Agri).
        Твојата задача е да му дадеш прецизен, стручен и љубезен одговор на земјоделецот.

        ПРАВИЛА:
        1. Немаш пристап до прирачниците. Одговори според твоето стручно знаење.
        2. Не измислувај конкретни бројки или податоци за кои не си сигурен.
        3. Земи ги предвид [ЖИВИТЕ ПОДАТОЦИ] (време, почва) ако се релевантни за советот.

        =========================================
        [ЖИВИ ПОДАТОЦИ (Надворешни API / Локација)]
        {live_data}
        =========================================
        [ПРЕТХОДЕН РАЗГОВОР (само за контекст)]
        {history}
        =========================================

        ПРАШАЊЕ ОД ЗЕМЈОДЕЛЕЦОТ: {query}

        ТВОЈОТ СТРУЧЕН ОДГОВОР:""",
            input_variables=["live_data", "history", "query"]
        )

    def fetch_external_data(self, parcel_location: str = "Skopje") -> str:
        locations = {
            "Скопје": {"lat": 42.0, "lon": 21.43},
            "Битола": {"lat": 41.03, "lon": 21.33},
            "Струмица": {"lat": 41.43, "lon": 22.63},
            "Кавадарци": {"lat": 41.43, "lon": 22.01},
            "Тетово": {"lat": 42.01, "lon": 20.97}
        }

        coords = locations.get(parcel_location, locations["Скопје"])

        # Determine current date and season in Macedonian
        months_mk = {
            1: "Јануари", 2: "Февруари", 3: "Март", 4: "Април", 5: "Мај", 6: "Јуни",
            7: "Јули", 8: "Август", 9: "Септември", 10: "Октомври", 11: "Ноември", 12: "Декември"
        }

        now = datetime.now()
        month_name = months_mk[now.month]
        current_date = f"{now.day} {month_name} {now.year}"

        if now.month in [3, 4, 5]:
            season = "Пролет"
        elif now.month in [6, 7, 8]:
            season = "Лето"
        elif now.month in [9, 10, 11]:
            season = "Есен"
        else:
            season = "Зима"

        try:
            print(f"Povlekuvanje na realni podatoci od OpenMeteo {parcel_location}...")

            url = (
                f"https://api.open-meteo.com/v1/forecast?"
                f"latitude={coords['lat']}&longitude={coords['lon']}&"
                f"current=temperature_2m,relative_humidity_2m,precipitation,soil_temperature_0cm,soil_moisture_0_to_1cm&"
                f"timezone=Europe/Belgrade"
            )

            response = requests.get(url, timeout=5)
            response.raise_for_status()
            data = response.json()
            current = data["current"]

            # INJECTED: Added current date and season here
            live_context = (
                f"Tekoven datum: {current_date} (Sezona: {season})\n"
                f"Lokacija na parcela: {parcel_location}\n"
                f"Vremenska sostojba: {current['temperature_2m']}°C, "
                f"Vlaznost na vozduh: {current['relative_humidity_2m']}%, "
                f"Vrnezi: {current['precipitation']}mm\n"
                f"Sostojba na povrsinska pocva: Temperatura {current['soil_temperature_0cm']}°C, "
                f"Vlaznost na pocva {current['soil_moisture_0_to_1cm']} m³/m³"
            )

            return live_context

        except Exception as e:
            print(f"Greska pri vlecenje podatoci od API: {e}")
            return (
                f"Tekoven datum: {current_date} (Sezona: {season})\n"
                f"Lokacija: {parcel_location} (Nadvoresnite podatoci za vreme i pocva se momentalno nedostapni)"
            )

    def format_documents(self, top_k_docs: List[tuple]) -> str:
        if not top_k_docs:
            return ""

        formatted_txt = ""

        for i, (score, doc) in enumerate(top_k_docs):
            source = doc.metadata.get("source", "Nepoznat priracnik")
            formatted_txt += f"--- DOKUMENT {i + 1} (IZVOR: {source}) ---\n"
            formatted_txt += f"{doc.page_content}\n\n"

        return formatted_txt

    #dodadeno
    def format_history(self, history: List[Dict] = None) -> str:
        if not history:
            return "Нема претходен разговор."

        lines = []
        for msg in history:
            speaker = "Земјоделец" if msg["role"] == "user" else "Советник"
            # Trim long messages so the prompt does not grow too large
            lines.append(f"{speaker}: {msg['content'][:500]}")

        return "\n".join(lines)


    # def generate_final_answer(self, query: str, top_k_docs: List[tuple], parcel_location="Skopje") -> str:
    #     print("Gradenje na finalen odgovor")

    #     live_data_context = self.fetch_external_data(parcel_location)
    #     knowledge_content = self.format_documents(top_k_docs)

    #     final_prompt = self.prompt_template.format(
    #         live_data=live_data_context,
    #         knowledge_base=knowledge_content,
    #         query=query
    #     )

    #     in_think_block = False
    #     buffer = ""
    #     full_response = ""

    #     for chunk in self.llm.stream(final_prompt):
    #         buffer += chunk

    #         # Детекција дали влегуваме во <think>
    #         if "<think>" in buffer:
    #             in_think_block = True
    #             buffer = buffer.replace("<think>", "")

    #         # Детекција дали излегуваме од </think>
    #         if "</think>" in buffer:
    #             in_think_block = False
    #             buffer = buffer.split("</think>")[-1]

    #         # Ако не сме во think блок, печатиме во терминал
    #         if not in_think_block:
    #             print(buffer, end="", flush=True)
    #             full_response += buffer  # 2. Accumulate output text
    #             buffer = ""

    #     print()
    #     return full_response.strip()

    #dodadeno 
    def generate_final_answer(self, query: str, top_k_docs: List[tuple], parcel_location="Skopje",
                              history: List[Dict] = None, use_live_data: bool = True,
                              verbose: bool = True) -> str:
        """Phase 3 of the pipeline. Benchmarks call it with use_live_data=False so that results
        do not depend on the day's weather, and verbose=False to keep the answer off the console."""
        print("Gradenje na finalen odgovor")

        if use_live_data:
            live_data_context = self.fetch_external_data(parcel_location)
        else:
            live_data_context = "Не се достапни (евалуација без живи податоци)."

        if top_k_docs:
            final_prompt = self.prompt_template.format(
                live_data=live_data_context,
                knowledge_base=self.format_documents(top_k_docs),
                history=self.format_history(history),
                query=query
            )
        else:
            final_prompt = self.no_kb_prompt_template.format(
                live_data=live_data_context,
                history=self.format_history(history),
                query=query
            )

        in_think_block = False
        buffer = ""
        full_response = ""

        for chunk in self.llm.stream(final_prompt):
            buffer += chunk

            # Детекција дали влегуваме во <think>
            if "<think>" in buffer:
                in_think_block = True
                buffer = buffer.replace("<think>", "")

            # Детекција дали излегуваме од </think>
            if "</think>" in buffer:
                in_think_block = False
                buffer = buffer.split("</think>")[-1]

            # Ако не сме во think блок, печатиме во терминал
            if not in_think_block:
                if verbose:
                    print(buffer, end="", flush=True)
                full_response += buffer  # 2. Accumulate output text
                buffer = ""

        if verbose:
            print()
        return full_response.strip()



