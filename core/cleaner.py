import os, re

MACEDONIAN_PATTERNS = [
    r'[\u0400-\u04FF]$',
]
heavy_replacements = {
    r'\bвп\b': 'во', r'\bпп\b': 'по', r'\bсп\b': 'со',
    r'\bдп\b': 'до', r'\bпд\b': 'од', r'\bштп\b': 'што',
    r'\bкпи\b': 'кои', r'\bкакп\b': 'како',
    r'\bплпдпред\b': 'плодоред', r'\bппчв(и|а|ата)\b': r'почв\1',
    r'\bпбрабптка(та)?\b': r'обработка\1', r'\bдлабпчин(а|ата)\b': r'длабочин\1',
    r'\bдлабпкп\b': 'длабоко', r'\bфпсфпр\b': 'фосфор',
    r'\bпринпс\b': 'принос', r'\bпптималн(иот|а)\b': r'оптималн\1',
    r'\bрпк(от)?\b': r'рок\1', r'\bуслпви\b': 'услови',
    r'\bппвршина\b': 'површина', r'\bбплест(и|ите)\b': r'болест\1',
    r'\bпзими(от)?\b': r'озими\1', r'\bпкппни\b': 'окопни',
    r'\bсклпп\b': 'склоп', r'\bпкплу\b': 'околу',
    r'\bпбезбеди\b': 'обезбеди', r'\bппмалат(а|и)\b': r'помалат\1',
    r'\bптппрнпст\b': 'отпорност', r'\bпткплку\b': 'отколку',
    r'\bппдпбри\b': 'подобри', r'\bппвиспк\b': 'повисок',
    r'\bлпшп\b': 'лошо', r'\bпрпблем\b': 'проблем',
    r'\bппчетпк\b': 'почеток', r'\bпстатпк(от)?\b': r'остаток\1',
    r'\bпплпвина\b': 'половина', r'\bпптреба\b': 'потреба',
    r'\bппранп\b': 'порано', r'\bдубрив(а|ата)\b': r'ѓубрив\1',
    r'\bдубрен(и|е)\b': r'ѓубрен\1', r'оетп\b': 'њето', r'ое\b': 'ње',
    r'пт\b': 'от',
    "дпбитпчниот": "добиточниот",
    "дпбитпчен": "добиточен",
    "грашпк": "грашок",
    "грашпкот": "грашокот",
    "грапр": "граор",
    "грапрот": "граорот",
    "пдгледуваат": "одгледуваат",
    "прпизпдствп": "производство",
    "сенп": "сено",
    "сенптп": "сеното",
    "ппдпбрп": "подобро",
    "ппгплеми": "поголеми",
    "принпси": "приноси",
    "спнчпглед": "сончоглед",
    "фпсфпрот": "фосфорот"
}


class TextCleaner:
    def __init__(self, merge_broken_paragraphs: bool = True, remove_page_nums: bool = True,
                 remove_figure_markers: bool = True):
        self.merge_broken_paragraphs = merge_broken_paragraphs
        self.remove_page_nums = remove_page_nums
        self.remove_figure_markers = remove_figure_markers
        self.new_para_start = re.compile(
            r'^('
            r'#{1,6}\s+|'  # Markdown naslovi
            r'(Глава|Дел|Поглавје)\s+[\dIVX\.]+[\.:]?\s*|'  # Glava 1, Part IV, Poglavje 3.1
            r'\d+[\.\、]\s*|'  # 1. 1、 
            r'[A-ZА-Я]\.\s*|'  # А. B. (Numbering)
            r'[-\*\+•]\s+|'  # Lists
            r'Слика\s*\d+|Табела\s*\d+|'  # Picture 1, Table 5
            r'Figure\s*\d+|Table\s*\d+'  # Figures/Tabels (латиница)
            r')', re.IGNORECASE
        )

        self.sentence_end_punct = re.compile(r'[。！？.!?…）\)」』"\']+\s*$')

        self.clean_vocab = set()
        common_words = [
            "во", "до", "со", "од", "по", "за", "што", "кои", "кој", "која", "коренот",
            "како", "ова", "оваа", "овој", "овие", "оноа", "но", "го", "овоштарство",
            "почва", "почвата", "почви", "овошки", "овошките", "овоштарници", "овоштарник",
            "плодоред", "обработка", "обработката", "длабочина", "длабочината", "длабоко",
            "фосфор", "принос", "приноси", "оптимален", "оптимална", "услови", "условите",
            "површина", "болест", "болести", "болестите", "озими", "озимиот", "окопни",
            "склоп", "околу", "обезбеди", "помали", "отпорност", "отколку", "подобри",
            "повисок", "лошо", "проблем", "почеток", "остаток", "половина", "потреба",
            "порано", "добиточен", "добиточниот", "грашок", "грашокот", "граор", "граорот",
            "одгледуваат", "производство", "сено", "сеното", "подобро", "поголеми",
            "сончоглед", "фосфорот", "вода", "водата", "восок", "прополис", "отров",
            "роеви", "цветот", "цветовите", "цветање", "цветањето", "медоносни", "медоносните",
            "многу", "покрај", "користа", "поголема", "добивката", "остваруваат", "земјоделците",
            "извршеното", "нивното", "истовремено", "производи", "опрашување", "опрашувањето",
            "плодови", "плодовите", "овошните", "овоштарниците", "овоштарникот", "потребниот"
        ]
        self.clean_vocab.update(common_words)

        raw_izlez_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw_izlez.txt")
        if os.path.exists(raw_izlez_path):
            try:
                with open(raw_izlez_path, 'r', encoding='utf-8', errors='ignore') as f:
                    word_count = 0
                    for line in f:
                        words = re.findall(r'[\u0400-\u04FF]+', line)
                        for w in words:
                            w_lower = w.lower()
                            if 'о' in w_lower:
                                self.clean_vocab.add(w_lower)
                                word_count += 1
                print(f"[TextCleaner] Successfully loaded {len(self.clean_vocab)} unique words from vocabulary.")
            except Exception as e:
                print(f"[TextCleaner] Warning: Failed to load vocabulary file: {e}")


        # for one time compiling, not on every document
        self.compile_patterns()

    def _should_merge_lines(self, current: str, next: str) -> bool:

        # ako zavrsuva so znak za kraj na recenica togas ne spojuvame
        if self.sentence_end_punct.search(current):
            return False
        # ako sledna linija e naslov ili lista, ne spojuvaj
        if self.new_para_start.match(next):
            return False
        # naslov e ili nekoja kratka linija
        if len(current) < 10:
            return False

        return True

    def _merge_two_lines(self, line1: str, line2: str) -> str:
        result = line1 + " " + line2

        if line1.endswith('-'):
            result = line1[:-1] + line2

        return result

    def _merge_broken_paragraphs(self, text: str) -> str:
        lines = text.split('\n')

        if len(lines) < 2:
            return text

        result = []
        i = 0
        while i < len(lines):
            curr = lines[i].strip()
            if not curr:
                result.append("")
                i += 1
                continue

            while i + 1 < len(lines) and self._should_merge_lines(curr, lines[i + 1].strip()):
                curr = self._merge_two_lines(curr, lines[i + 1].strip())
                i += 1

            result.append(curr)
            i += 1

        return '\n'.join(result)

    def _correct_corrupted_word(self, word: str) -> str:
        """Generates replacement combinations of p -> o and checks against the clean vocab."""
        w_lower = word.lower()
        if 'п' not in w_lower:
            return word

        p_indices = [i for i, char in enumerate(word) if char.lower() == 'п']
        n = len(p_indices)
        if n > 4:
            return word

        for i in range(1, 1 << n):
            candidate = list(word)
            for bit in range(n):
                if (i >> bit) & 1:
                    idx = p_indices[bit]
                    candidate[idx] = 'о' if word[idx].islower() else 'О'
            candidate_str = "".join(candidate)
            if candidate_str.lower() in self.clean_vocab:
                return candidate_str

        return word

    def _fix_yuscii_encoding_bugs(self, text: str) -> str:
        text = re.sub(r'пт\b', 'от', text)
        for wrong, right in heavy_replacements.items():
            text = re.sub(wrong, right, text)

        words = re.findall(r'[\u0400-\u04FF]+', text)
        unique_words = sorted(list(set(words)), key=len, reverse=True)

        for word in unique_words:
            corrected = self._correct_corrupted_word(word)
            if corrected != word:
                text = re.sub(rf'\b{re.escape(word)}\b', corrected, text)

        text = re.sub(r'аое\b', 'ање', text)
        text = re.sub(r'уваое\b', 'ување', text)
        text = re.sub(r'неое\b', 'нење', text)

        return text


    def _remove_toc_enhanced(self, text: str) -> str:
        return self.toc_pattern.sub('', text)

    def _remove_headers_footers(self, text:str) -> str:
        if self.remove_page_nums:
            return self.page_num_pattern.sub("", text)
        return text

    def _remove_figure_table_markers(self, text: str) -> str:
        if self.remove_figure_markers:
            return self.fig_table_marker_pattern.sub('', text)
        return text

    def _remove_spaces(self, text: str) -> str:
        text = self.multi_space_pattern.sub('', text)
        text = self.multi_newline_pattern.sub('', text)

        return text.strip()

    def _transliterate_latin_to_cyrillic(self, text: str) -> str:
        if not text:
            return text

        latin_chars = sum(1 for c in text if c.isalpha() and ord(c) < 128)
        cyrillic_chars = sum(1 for c in text if '\u0400' <= c <= '\u04FF')
        total_alpha = latin_chars + cyrillic_chars

        if total_alpha == 0 or (latin_chars / total_alpha) < 0.6:
            return text

        broken_char_map = {
            '{': 'ш', '}': 'ж',
            '~': 'ч', '`': 'ѓ',
            '|': 'ѓ',
        }
        for wrong, right in broken_char_map.items():
            text = text.replace(wrong, right)

        digraphs = [
            ('nj', 'њ'), ('Nj', 'Њ'), ('NJ', 'Њ'),
            ('lj', 'љ'), ('Lj', 'Љ'), ('LJ', 'Љ'),
            ('dz', 'ѕ'), ('Dz', 'Ѕ'), ('DZ', 'Ѕ'),
            ('dj', 'ѓ'), ('Dj', 'Ѓ'), ('DJ', 'Ѓ'),
            ('gj', 'ѓ'), ('Gj', 'Ѓ'), ('GJ', 'Ѓ'),
            ('kj', 'ќ'), ('Kj', 'Ќ'), ('KJ', 'Ќ'),
            ('zh', 'ж'), ('Zh', 'Ж'), ('ZH', 'Ж'),
            ('sh', 'ш'), ('Sh', 'Ш'), ('SH', 'Ш'),
            ('ch', 'ч'), ('Ch', 'Ч'), ('CH', 'Ч'),
        ]

        for lat, cyr in digraphs:
            text = text.replace(lat, cyr)

        single_map = {
            'a': 'а', 'b': 'б', 'v': 'в', 'g': 'г', 'd': 'д',
            'e': 'е', 'z': 'з', 'i': 'и', 'j': 'ј', 'k': 'к',
            'l': 'л', 'm': 'м', 'n': 'н', 'o': 'о', 'p': 'п',
            'r': 'р', 's': 'с', 't': 'т', 'u': 'у', 'f': 'ф',
            'h': 'х', 'c': 'ц',
            'A': 'А', 'B': 'Б', 'V': 'В', 'G': 'Г', 'D': 'Д',
            'E': 'Е', 'Z': 'З', 'I': 'И', 'J': 'Ј', 'K': 'К',
            'L': 'Л', 'M': 'М', 'N': 'Н', 'O': 'О', 'P': 'П',
            'R': 'Р', 'S': 'С', 'T': 'Т', 'U': 'У', 'F': 'Ф',
            'H': 'Х', 'C': 'Ц',
        }

        result = []
        for char in text:
            if char in single_map:
                result.append(single_map[char])
            else:
                result.append(char)

        return ''.join(result)

    def compile_patterns(self):
        # regexes
        # 1. Regex за Табела на содржини (наоѓа линии со многу точки кои завршуваат на бројка)
        # пр: "Вовед .................... 5"
        self.toc_pattern = re.compile(r'^.{0,60}(?:\.{4,}|…{2,}|_{4,})\s*\d+\s*$', re.MULTILINE)

        # 2. Regex за изолирани броеви на страници (линија што содржи само бројка, евентуално со цртички)
        # пр: "- 12 -", "  45  "
        self.page_num_pattern = re.compile(r'^\s*-?\s*\d+\s*-?\s*$', re.MULTILINE)

        # 3. Regex за празни Слика/Табела маркери (линии што содржат САМО "Слика 1" и ништо друго)
        self.fig_table_marker_pattern = re.compile(r'^\s*(Слика|Табела|Figure|Table)\s*\d+[\.\:]?\s*$', re.IGNORECASE | re.MULTILINE)

        # 4. Regex за чистење на екстра празни места
        self.multi_space_pattern = re.compile(r'[ \t]{2,}')
        self.multi_newline_pattern = re.compile(r'\n{3,}')


    def clean(self, text: str):
        if not text:
            return ""

        cleaned_text = text

        cleaned_text = self._transliterate_latin_to_cyrillic(cleaned_text)
        cleaned_text = self._fix_yuscii_encoding_bugs(cleaned_text)
        cleaned_text = self._remove_toc_enhanced(cleaned_text)
        cleaned_text = self._remove_headers_footers(cleaned_text)
        cleaned_text = self._remove_figure_table_markers(cleaned_text)


        if self.merge_broken_paragraphs:
            cleaned_text = self._merge_broken_paragraphs(cleaned_text)

        cleaned_text = self._remove_spaces(cleaned_text)


        return cleaned_text
