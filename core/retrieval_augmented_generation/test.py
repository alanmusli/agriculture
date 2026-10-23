# # import os
# # from query_processor import QueryProcessor
# #
# # def run_retrieval_demo(query: str, image_path: str = None):
# #     # 1. Иницијализација на процесорот
# #     processor = QueryProcessor(vlm_model="llava")
# #
# #     # 2. Процесирање на прашањето (Фаза 1 од дијаграмот)
# #     print("\n--- Процесирање на прашањето ---")
# #     original_q, img_desc, weighted_phrases = processor.process(query, img_path=image_path)
# #
# #     # 3. Приказ на резултатите од фазата за реконструкција
# #     print(f"\n✅ Оригинално прашање: {original_q}")
# #     if image_path:
# #         print(f"👁️ Контекст од слика: {img_desc}")
# #
# #     print("\n⚖️ Тежински фрази за пребарување (Weighted Search Phrases):")
# #     for term, weight in weighted_phrases.items():
# #         print(f"  - {term}: {weight}")
# #
# #     print("\n--- Спремни за Фаза 2 (Retrieval) ---")
# #     # Овде подоцна ќе го закачиме retriever.py кој ќе ги користи овие фрази!
# #
# #
# # if __name__ == "__main__":
# #     # Test bez slika
# #     # test_query = "Имам проблем со јачменот – листовите добиваат кафени дамки со жолта линија околу нив, а забележав и присуство на ситни црни точки. Дали е ова фузариоза или нешто друго и како да реагирам?"
# #     # run_retrieval_demo(test_query)
# #
# #     slika = "../../data/sick_beans.jpg"
# #
# #     # Прашањето што го поставуваш во комбинација со сликата
# #     prasanje = "Што му фали на растениево и како да го третирам?"
# #
# #     if os.path.exists(slika):
# #         run_retrieval_demo(prasanje, image_path=slika)
# #     else:
# #         print(f"Slikata {slika} ne e pronajdena!")
#
#
# import os
# from query_processor import QueryProcessor
# from retriever import Retriever
#
#
# def run_full_rag_test(query: str, image_path: str = None):
#     print("=" * 60)
#     print("🚀 СТАРТУВАЊЕ НА МУЛТИМОДАЛЕН ХИБРИДЕН RAG ТЕСТ")
#     print("=" * 60)
#
#     # 1. Иницијализација на компонентите
#     # (Осигурај се дека имињата на моделите се точни за твојата околина)
#     query_processor = QueryProcessor(vlm_model="llava")
#     retriever = Retriever(llm_model="shennong_agri", top_k=3)
#
#     # 2. ФАЗА 1: Процесирање на прашањето и екстракција на фрази со твојот llm_client
#     print("\n[ФАЗА 1] Процесирање и реконструкција на прашањето...")
#     original_q, img_desc, weighted_phrases = query_processor.process(query, img_path=image_path)
#
#     print(f"\n✅ Оригинално прашање: {original_q}")
#     if image_path:
#         print(f"👁️ Контекст од слика (VLM): {img_desc}")
#
#     print("⚖️ Извлечени тежински фрази од Shennong-Agri:")
#     for term, weight in weighted_phrases.items():
#         print(f"   - {term}: {weight}")
#
#     # 3. ФАЗА 2: Трикрако хибридно пребарување во PostgreSQL
#     print("\n[ФАЗА 2] Пуштање на трикрако пребарување (Query + HyDE + Keywords)...")
#     ranked_results = retriever.retrieve(original_q, weighted_phrases)
#
#     # 4. ПРИКАЗ НА РЕЗУЛТАТИТЕ
#     print("\n" + "=" * 50)
#     print(f"🎯 ФИНАЛНО РАНГИРАНИ ТОП {len(ranked_results)} ДОКУМЕНТИ ОД БАЗАТА:")
#     print("=" * 50)
#
#     if not ranked_results:
#         print("❌ Базата не врати ниту еден релевантен чанк. Проверете дали е полна.")
#         return
#
#     for i, (score, doc) in enumerate(ranked_results):
#         print(f"\n[РАНГ #{i + 1}] 🏆 Финален Комбиниран Скор: {score:.4f}")
#         print(f"📂 Извор: {doc.metadata.get('source', 'Непознато')}")
#         print(f"🔑 Клучни зборови во чанкот (од Ingestion): {doc.metadata.get('keywords', {})}")
#         print(f"📄 Текст на чанкот:\n{doc.page_content[:400]}...")
#         print("-" * 50)
#
#         # ... претходниот код од test_rag.py ...
#
#         # 5. ФАЗА 3: CONTEXT BUILDER & FINAL ANSWER
#     from context_builder import ContextBuilder
#
#     context_builder = ContextBuilder(llm_model="shennong_agri")
#
#     print("\n" + "=" * 50)
#     print("✨ ФИНАЛЕН ОДГОВОР ОД СИСТЕМОТ ✨")
#     print("=" * 50)
#
#     final_response = context_builder.generate_final_answer(
#         query=original_q,
#         top_k_docs=ranked_results,
#         parcel_location="Битола"
#     )
#
#     print("\n" + final_response)
#     print("\n" + "=" * 50)
#
#
# if __name__ == "__main__":
#     # Тест прашање за грашок (кое веќе го имаме во базата како чанк)
#     test_query = "Кои се оптималните рокови за сеидба на озимиот грашок и колку семе е потребно?"
#
#     # Ако сакаш да тестираш и со слика, одкоментирај ја линијата подолу и стави патека
#     # test_image = "../data/test_slika.jpg"
#     test_image = None
#
#     run_full_rag_test(test_query, image_path=test_image)


import os
import concurrent.futures
from query_processor import QueryProcessor
from retriever import Retriever
from context_builder import ContextBuilder


def run_full_rag_test(query: str, image_path: str = None):
    print("=" * 60)
    print("🚀 СТАРТУВАЊЕ НА МУЛТИМОДАЛЕН ХИБРИДЕН RAG ТЕСТ (ПАРАЛЕЛНО)")
    print("=" * 60)

    # 1. Иницијализација на компонентите
    query_processor = QueryProcessor(vlm_model="llava")
    retriever = Retriever(llm_model="shennong_agri", top_k=3)
    context_builder = ContextBuilder(llm_model="shennong_agri")

    # 2. ФАЗА 1: ПАРАЛЕЛНО Процесирање (Екстракција + HyDE)
    print("\n[ФАЗА 1] ⚙️ Системот процесира паралелно (Клучни зборови + HyDE)...")

    with concurrent.futures.ThreadPoolExecutor() as executor:
        # ЗАБЕЛЕШКА: Провери дали во query_processor параметарот се вика image_path или img_path
        future_keywords = executor.submit(query_processor.process, query, img_path=image_path)
        future_hyde = executor.submit(retriever.generate_hyde, query)

        # Чекаме двете да завршат
        original_q, img_desc, weighted_phrases = future_keywords.result()
        hyde_text = future_hyde.result()

    print(f"\n✅ Оригинално прашање: {original_q}")
    if image_path:
        print(f"👁️ Контекст од слика (VLM): {img_desc}")

    print("⚖️ Извлечени тежински фрази од Shennong-Agri:")
    for term, weight in weighted_phrases.items():
        print(f"   - {term}: {weight}")

    # 3. ФАЗА 2: Трикрако хибридно пребарување во PostgreSQL
    print("\n[ФАЗА 2] 🔍 Пуштање на трикрако пребарување во базата на знаење...")
    # ЗАБЕЛЕШКА: Осигурај се дека методот retrieve() во retriever.py го прима параметарот pregenerated_hyde
    ranked_results = retriever.retrieve(original_q, weighted_phrases, pregenerated_hyde=hyde_text)

    # 4. ПРИКАЗ НА РЕЗУЛТАТИТЕ
    print("\n" + "=" * 50)
    print(f"🎯 ФИНАЛНО РАНГИРАНИ ТОП {len(ranked_results)} ДОКУМЕНТИ ОД БАЗАТА:")
    print("=" * 50)

    if not ranked_results:
        print("❌ Базата не врати ниту еден релевантен чанк. Проверете дали е полна.")
        return

    for i, (score, doc) in enumerate(ranked_results):
        print(f"\n[РАНГ #{i + 1}] 🏆 Финален Комбиниран Скор: {score:.4f}")
        print(f"📂 Извор: {doc.metadata.get('source', 'Непознато')}")
        print(f"🔑 Клучни зборови во чанкот (од Ingestion): {doc.metadata.get('keywords', {})}")
        print(f"📄 Текст на чанкот:\n{doc.page_content[:400]}...")
        print("-" * 50)

    # 5. ФАЗА 3: CONTEXT BUILDER & FINAL ANSWER СО СТРИМИНГ
    print("\n" + "=" * 50)
    print("✨ ФИНАЛЕН ОДГОВОР ОД СИСТЕМОТ ✨")
    print("=" * 50)

    # Повик до стриминг методот (текстот ќе се испишува директно во терминал)
    context_builder.generate_final_answer(
        query=original_q,
        top_k_docs=ranked_results,
        parcel_location="Битола"
    )

    print("=" * 50)


if __name__ == "__main__":
    test_query = "Кои се оптималните рокови за сеидба на озимиот грашок и колку семе е потребно?"
    test_image = None

    run_full_rag_test(test_query, image_path=test_image)