
#TEST
# import os, re
# from langchain_community.document_loaders import PyMuPDFLoader
#
# def _fix_yuscii_encoding_bugs(text: str) -> str:
#     # 1. Поправка на членување (-от, -та, -то)
#     # Јачменпт -> Јачменот, пткплку -> отколку
#     text = re.sub(r'пт\b', 'от', text)
#
#     # 2. Поправка на предлози и чести зборови
#     heavy_replacements = {
#         r'\bвп\b': 'во', r'\bпп\b': 'по', r'\bсп\b': 'со',
#         r'\bдп\b': 'до', r'\bпд\b': 'од', r'\bштп\b': 'што',
#         r'\bкпи\b': 'кои', r'\bкакп\b': 'како',
#         r'\bплпдпред\b': 'плодоред', r'\bппчв(и|а|ата)\b': r'почв\1',
#         r'\bпбрабптка(та)?\b': r'обработка\1', r'\bдлабпчин(а|ата)\b': r'длабочин\1',
#         r'\bдлабпкп\b': 'длабоко', r'\bфпсфпр\b': 'фосфор',
#         r'\bпринпс\b': 'принос', r'\bпптималн(иот|а)\b': r'оптималн\1',
#         r'\bрпк(от)?\b': r'рок\1', r'\bуслпви\b': 'услови',
#         r'\bппвршина\b': 'површина', r'\bбплест(и|ите)\b': r'болест\1',
#         r'\bпзими(от)?\b': r'озими\1', r'\bпкппни\b': 'окопни',
#         r'\bсклпп\b': 'склоп', r'\bпкплу\b': 'околу',
#         r'\bпбезбеди\b': 'обезбеди', r'\bппмалат(а|и)\b': r'помалат\1',
#         r'\bптппрнпст\b': 'отпорност', r'\bпткплку\b': 'отколку',
#         r'\bппдпбри\b': 'подобри', r'\bппвиспк\b': 'повисок',
#         r'\bлпшп\b': 'лошо', r'\bпрпблем\b': 'проблем',
#         r'\bппчетпк\b': 'почеток', r'\bпстатпк(от)?\b': r'остаток\1',
#         r'\bпплпвина\b': 'половина', r'\bпптреба\b': 'потреба',
#         r'\bппранп\b': 'порано', r'\bдубрив(а|ата)\b': r'ѓубрив\1',
#         r'\bдубрен(и|е)\b': r'ѓубрен\1', r'оетп\b': 'њето', r'ое\b': 'ње',
#         r'пт\b': 'от'
#     }
#     for wrong, right in heavy_replacements.items():
#         text = re.sub(wrong, right, text)
#
#     # 3. Поправка на 'ое' во 'ње' (прибираоетп -> прибирањето)
#     # Ова е малку потешко бидејќи 'ое' постои легитимно (пр. 'мое'),
#     # но на крајот од глаголски именки секогаш е 'ње'.
#     text = re.sub(r'аое\b', 'ање', text)
#     text = re.sub(r'уваое\b', 'ување', text)
#     text = re.sub(r'неое\b', 'нење', text)
#
#     # 4. Враќање на оштетеното 'о' внатре во зборовите.
#     # Ова бара внимателен Regex за да не ги уништи вистинските букви 'п'.
#     # Пример: плпдпред -> плодоред, пбрабптка -> обработка
#     # Ќе го оставиме ова за следен чекор ако горните 3 не се доволни.
#
#     return text
#
#
#
# def extract_pdf_to_txt(file_path: str, output_txt_path: str):
#     print(f"Starting the extraction from: {file_path}")
#
#     # 1. Читање на PDF-от
#     loader = PyMuPDFLoader(file_path)
#
#     raw_docs = loader.load()
#     print(f"Loaded {len(raw_docs)} pages.")
#
#     print(f"Writing raw text to {output_txt_path}...")
#
#     # 2. Отворање на .txt фајл за запишување (задолжително utf-8 за кирилица)
#     with open(output_txt_path, "w", encoding="utf-8") as file:
#         for i, doc in enumerate(raw_docs):
#             # Додаваме јасен визуелен маркер за почеток на секоја страна
#             file.write(f"\n{'=' * 20} СТРАНИЦА {i + 1} {'=' * 20}\n\n")
#             new_content = _fix_yuscii_encoding_bugs(doc.page_content)
#             file.write(new_content)
#             file.write("\n")
#
#     print("Successfully exported! Open the .txt file to analyze the noise.")
#
#
# if __name__ == "__main__":
#     sample_pdf = "../data/seidba-na-ozimi-jacmen.pdf"
#     output_txt = "../data/raw_izlez_jacmen.txt"  # Овде ќе се зачува текстот
#
#     if os.path.exists(sample_pdf):
#         extract_pdf_to_txt(sample_pdf, output_txt)
#     else:
#         print(f"Error: Could not find the file {sample_pdf}")