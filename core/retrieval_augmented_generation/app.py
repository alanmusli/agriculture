import os
import concurrent.futures
import argparse
from query_processor import QueryProcessor
from retriever import Retriever
from context_builder import ContextBuilder
from db.session_manager import SessionManager


class AgriChatSystem:
    def __init__(self, top_k: int = 3):
        print("=" * 60)
        print("🌱 Inicijalizacija NA AGRI RAG SISTEMOT 🌱")
        print("=" * 60)

        self.query_processor = QueryProcessor(vlm_model="minicpm-v")
        self.retriever = Retriever(llm_model="shennong_agri", top_k=top_k)
        self.context_builder = ContextBuilder(llm_model="shennong_agri")

        self.session_manager = SessionManager()
        self.session_manager.init_db()
        self.session_id = self.session_manager.create_session(location="Македонија")

        print("\n✅ Sistemot е uspesno inicijaliziran i podgotven za rabota!\n")

    def chat_loop(self):
        print("🤖 RAG Agri Asistent (Vnesi 'exit', 'quit' ili 'q' za izlez)")
        print("-" * 60)

        while True:
            try:
                query = input("\nTvoeto Prasanje: ").strip()

                if query.lower() in ['exit', 'quit', 'q']:
                    print("\n Isklucuvanje na sistemot. Prijaten den!")
                    break

                if not query:
                    continue

                image_path = None
                if "[слика:" in query:
                    start_idx = query.find("[слика:") + 7
                    end_idx = query.find("]", start_idx)
                    image_path = query[start_idx:end_idx].strip()

                    query = query[:query.find("[слика:")].strip()

                if image_path:
                    print("\n⚙️ Sistemot procesira SEKVENCIJALNO (VLM + Klucni zborovi)...")
                    # Sekvencijalno: Spresucva Memory Thrashing pri vcituvanje na Llava i Shennong zaedno

                    # 1. Prvo Llava ja gleda slikata, pa Shennong gi vadi keywords.
                    original_q, img_desc, weighted_phrases = self.query_processor.process(query,
                                                                                          img_path=image_path)

                    # 2. Potoa (koga Llava ke се trgne оd RAM), Shennong generira HyDE
                    print("Generiranje HyDE hipoteticki odgovor...")
                    hyde_text = self.retriever.generate_hyde(original_q)

                else:
                    print("\n⚙️ Sistemot procesira Paralelno (Klucni zborovi + HyDE)...")

                    with concurrent.futures.ThreadPoolExecutor() as executor:
                        future_keywords = executor.submit(self.query_processor.process, query, img_path=None)
                        future_hyde = executor.submit(self.retriever.generate_hyde, query)

                        # Cekame da zavrsat site niski
                        original_q, img_desc, weighted_phrases = future_keywords.result()
                        hyde_text = future_hyde.result()

                # --- ФАЗА 2: Тројно Векторско Пребарување ---
                ranked_results = self.retriever.retrieve(original_q, weighted_phrases, pregenerated_hyde=hyde_text)

                if not ranked_results:
                    print("\nОдговор:\n" + "-" * 40)
                    print(
                        "Се извинувам, но не успеав да најдам релевантни информации во базата на знаење за ова прашање.")
                    print("-" * 40)
                    continue

                # --- ФАЗА 3: Градење контекст и финален одговор со СТРИМИНГ ---
                print("\nOdgovor:\n" + "=" * 50)

                chat_history = self.session_manager.get_history(self.session_id, limit=5)

                final_answer = self.context_builder.generate_final_answer(
                    query=original_q,
                    top_k_docs=ranked_results,
                    history=chat_history,
                    parcel_location="Македонија"
                )
                
                self.session_manager.add_message(self.session_id, "user", original_q)
                self.session_manager.add_message(self.session_id, "assistant", final_answer)

                print("=" * 50)

                # Печатење на изворите за транспарентност
                print("\n📖 Koristeni izvori:")
                for i, (score, doc) in enumerate(ranked_results):
                    source = doc.metadata.get('source', 'Nepoznat izvor')
                    print(f"  [{i + 1}] {source} (Score: {score:.4f})")

            except KeyboardInterrupt:
                # Фаќање на Ctrl+C за безбедно излегување
                print("\n\n👋 Nasilno prekinuvanje. Isklucuvanje na sistemot...")
                break
            except Exception as e:
                print(f"\n Nastana neocekuvana greska: {e}")


def main():
    parser = argparse.ArgumentParser(description="Shennong-Agri Интерактивен Терминал")
    parser.add_argument('--top-k', type=int, default=3, help='Број на документи за извлекување')

    args = parser.parse_args()

    app = AgriChatSystem(top_k=args.top_k)
    app.chat_loop()


if __name__ == "__main__":
    main()