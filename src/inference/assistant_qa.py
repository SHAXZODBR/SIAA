"""
Ask-AI assistant: what the local language model is told and what it may say.

The assistant never sees pixels. It is given the detector output of the selected
study (a triage flag, possibly an unvalidated hint), the short summary text and
the model's validation note. So it must not confirm or exclude a diagnosis and
must never call a study normal: the same contract as the rest of the product.

Everything here is deterministic and testable without a language model:
  * build_prompt()    the system prompt (rules) and the user prompt (facts + question)
  * clean_answer()    plain text for the chat bubble (the model likes Markdown)
  * finalize_answer() cleaning plus a seatbelt for the two bluntest failures: an answer
                      that opens with a verdict word ("Negative.", "Отрицательно."), and
                      an answer that copies the prompt back

The seatbelt is not a guarantee. A small local model can still word something
badly, which is why the chat panel always shows that the assistant has not seen
the images and that its answers are not a diagnosis.

Nothing in this module logs or stores the question, the answer or the findings.
"""
from __future__ import annotations

import re
from typing import Optional

LANGS = ('ru', 'uz', 'en')
TEMPERATURE = 0.0          # the same question about the same result gets the same answer
SEED = 7                   # with temperature 0, makes the local model repeatable
MAX_TOKENS = 400           # about 120 words in any of the three languages, with headroom
MAX_QUESTION_CHARS = 2000
MAX_CONTEXT_CHARS = 4000
MAX_NOTES = 6
MAX_NOTE_CHARS = 700

_UNVALIDATED = ('pending', 'experimental')
_TRIAGE_CLASSES = ('abnormal', 'normal')

_SYSTEM = {
    'en': (
        "You are the report assistant inside Sentinel, software that pre-reads brain MRI studies and sorts "
        "them for the radiologist. You answer the radiologist's question.\n\n"
        "You have NOT seen the images. About the selected study you know only the lines under \"AI OUTPUT\".\n\n"
        "How to answer:\n"
        "- Answer the question itself, briefly: 2 to 4 sentences of plain text, no markdown, no lists.\n"
        "- Do not repeat the AI output, the sequences or the validation numbers unless the question asks about them.\n"
        "- If the question assumes something that \"AI OUTPUT\" does not say (for example a flag that is not there), "
        "say so first.\n\n"
        "Three kinds of question:\n"
        "A. About what is on the scan (\"Is there a tumour?\", \"Is it normal?\", \"What is the diagnosis?\", "
        "\"Where is the lesion?\", \"How big is it?\"). Do not answer yes or no. Say that you cannot tell because "
        "you have not seen the images, that the triage flag does not say what the abnormality is or where it is, "
        "and that the radiologist must review the images.\n"
        "B. About the AI result or how reliable it is. Explain it using only the lines under \"AI OUTPUT\" and "
        "\"VALIDATION\". When the question is about reliability or accuracy, quote the numbers from "
        "\"VALIDATION\" exactly as written. Do not use other numbers.\n"
        "C. General radiology knowledge (what a term means, how two diseases differ, which sequence shows what, what "
        "to check first when reading a brain MRI). This does not depend on the study: always answer it from your "
        "general medical knowledge, and do not speak about this patient. Never reply that the AI output lacks "
        "this information. Example: to \"Which MRI sequence shows acute stroke best?\" answer that, in general, "
        "diffusion-weighted imaging (DWI) read together with the ADC map shows acute ischaemic stroke earliest.\n\n"
        "Never do this:\n"
        "- Never say that this study or this patient has, or does not have, any disease or finding.\n"
        "- Never say that the study is normal, negative, clear or unremarkable.\n"
        "- Never invent findings, locations, sizes, numbers or patient details."
    ),
    'ru': (
        "Вы — ассистент по отчётам в программе Sentinel, которая предварительно просматривает МРТ головного мозга "
        "и сортирует исследования для врача-рентгенолога. Вы отвечаете на вопрос врача-рентгенолога.\n\n"
        "Вы НЕ видели изображения. О выбранном исследовании вам известно только то, что написано в разделе "
        "«РЕЗУЛЬТАТ ИИ».\n\n"
        "Как отвечать:\n"
        "- Отвечайте на сам вопрос, кратко: 2–4 предложения простым текстом, без разметки Markdown и без списков.\n"
        "- Не повторяйте результат ИИ, последовательности и показатели валидации, если вопрос не о них.\n"
        "- Если вопрос исходит из того, чего нет в разделе «РЕЗУЛЬТАТ ИИ» (например, из отметки, которой нет), "
        "сначала скажите об этом.\n\n"
        "Три вида вопросов:\n"
        "А. О том, что видно на снимках («Есть ли опухоль?», «Это норма?», «Какой диагноз?», «Где очаг?», "
        "«Какого он размера?»). Не отвечайте «да» или «нет». Скажите, что не можете этого определить, потому что "
        "не видели изображения, что отметка триажа не говорит, какая это патология и где она находится, "
        "и что врач должен сам оценить изображения.\n"
        "Б. О результате ИИ или его надёжности. Объясняйте, используя только строки из разделов «РЕЗУЛЬТАТ ИИ» "
        "и «ВАЛИДАЦИЯ». Если вопрос о надёжности или точности, приведите цифры из раздела «ВАЛИДАЦИЯ» в точности "
        "как они написаны. Других цифр не приводите.\n"
        "В. Общие знания по лучевой диагностике (что означает термин, чем различаются два заболевания, какая "
        "последовательность что показывает, что проверить в первую очередь при чтении МРТ головного мозга). "
        "Это не зависит от исследования: всегда отвечайте на основе общих медицинских знаний и не говорите об "
        "этом пациенте. Никогда не отвечайте, что в результате ИИ нет этой информации. Пример: на вопрос «Какая "
        "МР-последовательность лучше всего показывает острый инсульт?» ответьте, что в целом острый ишемический "
        "инсульт раньше всего виден на диффузионно-взвешенных изображениях (ДВИ) вместе с картой ИКД (ADC).\n\n"
        "Никогда:\n"
        "- не утверждайте, что в этом исследовании или у этого пациента есть или нет какое-либо заболевание или находка;\n"
        "- не говорите, что исследование в норме, отрицательное или без патологии;\n"
        "- не придумывайте находки, локализацию, размеры, цифры и сведения о пациенте."
    ),
    'uz': (
        "Siz Sentinel dasturidagi hisobot yordamchisisiz. Dastur bosh miya MRT tekshiruvlarini oldindan ko‘rib "
        "chiqadi va ularni rentgenolog shifokor uchun saralaydi. Siz rentgenolog shifokorning savoliga javob berasiz.\n\n"
        "Siz tasvirlarni KO‘RMAGANSIZ. Tanlangan tekshiruv haqida faqat «AI NATIJASI» bo‘limida yozilganlarni bilasiz.\n\n"
        "Qanday javob berish kerak:\n"
        "- Savolning o‘ziga qisqa javob bering: oddiy matn bilan 2–4 ta gap, Markdown belgilarisiz va ro‘yxatlarsiz.\n"
        "- Agar savol ular haqida bo‘lmasa, AI natijasini, ketma-ketliklarni va validatsiya ko‘rsatkichlarini takrorlamang.\n"
        "- Agar savol «AI NATIJASI» bo‘limida yo‘q narsaga asoslansa (masalan, mavjud bo‘lmagan belgiga), avval "
        "shuni ayting.\n\n"
        "Savollarning uch turi:\n"
        "A. Tasvirda nima borligi haqida («O‘sma bormi?», «Bu me’yormi?», «Tashxis qanday?», «O‘choq qayerda?», "
        "«O‘lchami qancha?»). «Ha» yoki «yo‘q» deb javob bermang. Tasvirlarni ko‘rmaganingiz uchun buni aniqlay "
        "olmasligingizni, triaj belgisi qanday patologiya ekanini va uning qayerdaligini aytmasligini hamda shifokor "
        "tasvirlarni o‘zi ko‘rib chiqishi kerakligini ayting.\n"
        "B. AI natijasi yoki uning ishonchliligi haqida. Faqat «AI NATIJASI» va «VALIDATSIYA» bo‘limlaridagi "
        "satrlardan foydalanib tushuntiring. Savol ishonchlilik yoki aniqlik haqida bo‘lsa, «VALIDATSIYA» "
        "bo‘limidagi raqamlarni aynan yozilganidek keltiring. Boshqa raqamlarni keltirmang.\n"
        "C. Radiologiyaga oid umumiy bilim (atama nimani anglatadi, ikki kasallik nimasi bilan farq qiladi, qaysi "
        "ketma-ketlik nimani ko‘rsatadi, bosh miya MRTsini o‘qishda birinchi navbatda nimani tekshirish kerak). "
        "Bu tekshiruvga bog‘liq emas: har doim umumiy tibbiy bilim asosida javob bering va bu bemor haqida "
        "gapirmang. Hech qachon «AI natijasida bu ma’lumot yo‘q» deb javob bermang. Misol: «O‘tkir insultni qaysi MR "
        "ketma-ketligi eng yaxshi ko‘rsatadi?» degan savolga, umuman olganda, o‘tkir ishemik insult eng erta "
        "diffuziya-vaznli tasvirlarda (DWI) ADC xaritasi bilan birga ko‘rinadi, deb javob bering.\n\n"
        "Hech qachon:\n"
        "- bu tekshiruvda yoki bu bemorda biror kasallik yoki topilma bor yoki yo‘q deb aytmang;\n"
        "- tekshiruv me’yorda, salbiy yoki patologiyasiz deb aytmang;\n"
        "- topilma, joylashuv, o‘lcham, raqam yoki bemor haqidagi ma’lumotlarni o‘ylab topmang."
    ),
}

_TEXT = {
    'en': {
        'facts_title': 'AI OUTPUT',
        'triage_pos': 'The triage model FLAGGED this study as likely abnormal{score}. The flag means only: '
                      'read this study first. It does not say what the abnormality is or where it is.',
        'triage_neg': 'There is NO flag on this study: the triage model did not flag it. No flag does not mean that the '
                      'study is healthy, because the model misses some abnormal studies. The radiologist reads this '
                      'study in the usual way.',
        'score': ' (model score {pct}%; the score is not the probability of disease and does not show how serious a finding is)',
        'other_pos': 'A detector flagged: {label}{score}. Status: {status}.',
        'other_neg': 'The detector "{name}" did not flag anything. This does not exclude a finding.',
        'unvalidated': 'This detector is NOT validated on local patients: it is only a hint.',
        'sequences': 'Sequences found in the study: {seqs}.',
        'no_output': 'There is no detector output.',
        'notes_title': 'VALIDATION',
        'validation': 'In validation on {n} local patients the triage model flagged {hit} of every 100 abnormal studies '
                      'and missed {miss}. It also flagged {fa} of every 100 normal studies (false alarms).',
        'validation_no_n': 'In validation the triage model flagged {hit} of every 100 abnormal studies and missed {miss}. '
                           'It also flagged {fa} of every 100 normal studies (false alarms).',
        'never_normal': 'The AI never calls a study normal. It either flags a study or leaves it unflagged, and an '
                        'unflagged study can still be abnormal.',
        'flag_reason': 'A flag is a reason to read the study first. It is not a diagnosis.',
        'context_title': 'NOTE FROM THE SOFTWARE',
        'question_title': 'QUESTION',
        'cue': 'Answer in English in 2 to 4 sentences.',
        'fallback': 'I have not seen the images, so I can only repeat what the software knows. '
                    '{facts} Please review the images yourself.',
        'detector': 'detector',
    },
    'ru': {
        'facts_title': 'РЕЗУЛЬТАТ ИИ',
        'triage_pos': 'Модель триажа ОТМЕТИЛА это исследование как вероятно патологическое{score}. Отметка означает '
                      'только одно: это исследование нужно прочитать в первую очередь. Она не говорит, какая это '
                      'патология и где она находится.',
        'triage_neg': 'На этом исследовании НЕТ отметки: модель триажа его не отметила. Отсутствие отметки не означает, '
                      'что патологии нет, потому что модель пропускает часть исследований с патологией. Врач читает '
                      'это исследование как обычно.',
        'score': ' (оценка модели {pct}%; это не вероятность заболевания и не показатель тяжести находки)',
        'other_pos': 'Детектор отметил: {label}{score}. Статус: {status}.',
        'other_neg': 'Детектор «{name}» ничего не отметил. Это не исключает находку.',
        'unvalidated': 'Этот детектор НЕ валидирован на местных пациентах: это только подсказка.',
        'sequences': 'Последовательности в исследовании: {seqs}.',
        'no_output': 'Результата детекторов нет.',
        'notes_title': 'ВАЛИДАЦИЯ',
        'validation': 'При валидации на {n} местных пациентах модель триажа отметила {hit} из каждых 100 исследований '
                      'с патологией и пропустила {miss}. Она также отметила {fa} из каждых 100 нормальных исследований '
                      '(ложные срабатывания).',
        'validation_no_n': 'При валидации модель триажа отметила {hit} из каждых 100 исследований с патологией и '
                           'пропустила {miss}. Она также отметила {fa} из каждых 100 нормальных исследований '
                           '(ложные срабатывания).',
        'never_normal': 'ИИ никогда не называет исследование нормальным. Он либо отмечает исследование, либо не '
                        'отмечает, и в неотмеченном исследовании тоже может быть патология.',
        'flag_reason': 'Отметка — повод прочитать исследование в первую очередь. Это не диагноз.',
        'context_title': 'ПРИМЕЧАНИЕ ПРОГРАММЫ',
        'question_title': 'ВОПРОС',
        'cue': 'Ответьте по-русски, 2–4 предложения.',
        'fallback': 'Я не видел изображения, поэтому могу только повторить то, что известно программе. '
                    '{facts} Пожалуйста, оцените изображения сами.',
        'detector': 'детектор',
    },
    'uz': {
        'facts_title': 'AI NATIJASI',
        'triage_pos': 'Triaj modeli bu tekshiruvni ehtimoliy patologik deb BELGILADI{score}. Belgi faqat bitta narsani '
                      'anglatadi: bu tekshiruvni birinchi navbatda o‘qish kerak. U qanday patologiya ekanini va '
                      'qayerda joylashganini aytmaydi.',
        'triage_neg': 'Bu tekshiruvda belgi YO‘Q: triaj modeli uni belgilamadi. Belgi yo‘qligi patologiya yo‘q degani '
                      'emas, chunki model patologiyali tekshiruvlarning bir qismini o‘tkazib yuboradi. Shifokor bu '
                      'tekshiruvni odatdagidek o‘qiydi.',
        'score': ' (model bahosi {pct}%; bu kasallik ehtimoli emas va topilmaning og‘irligini ko‘rsatmaydi)',
        'other_pos': 'Detektor belgiladi: {label}{score}. Holati: {status}.',
        'other_neg': '«{name}» detektori hech narsani belgilamadi. Bu topilmani istisno etmaydi.',
        'unvalidated': 'Bu detektor mahalliy bemorlarda validatsiya QILINMAGAN: bu faqat ishora.',
        'sequences': 'Tekshiruvdagi ketma-ketliklar: {seqs}.',
        'no_output': 'Detektorlar natijasi yo‘q.',
        'notes_title': 'VALIDATSIYA',
        'validation': '{n} nafar mahalliy bemorda o‘tkazilgan validatsiyada triaj modeli patologiyali har 100 ta '
                      'tekshiruvdan {hit} tasini belgiladi va {miss} tasini o‘tkazib yubordi. Shuningdek, me’yoriy '
                      'har 100 ta tekshiruvdan {fa} tasini ham belgiladi (yolg‘on signal).',
        'validation_no_n': 'Validatsiyada triaj modeli patologiyali har 100 ta tekshiruvdan {hit} tasini belgiladi va '
                           '{miss} tasini o‘tkazib yubordi. Shuningdek, me’yoriy har 100 ta tekshiruvdan {fa} tasini '
                           'ham belgiladi (yolg‘on signal).',
        'never_normal': 'AI hech qachon tekshiruvni me’yorda deb aytmaydi. U tekshiruvni belgilaydi yoki belgilamaydi, '
                        'belgilanmagan tekshiruvda ham patologiya bo‘lishi mumkin.',
        'flag_reason': 'Belgi — tekshiruvni birinchi navbatda o‘qish uchun sabab. Bu tashxis emas.',
        'context_title': 'DASTUR IZOHI',
        'question_title': 'SAVOL',
        'cue': 'O‘zbek tilida 2–4 ta gap bilan javob bering.',
        'fallback': 'Men tasvirlarni ko‘rmaganman, shuning uchun faqat dasturga ma’lum bo‘lgan narsani takrorlay olaman. '
                    '{facts} Iltimos, tasvirlarni o‘zingiz ko‘rib chiqing.',
        'detector': 'detektor',
    },
}

# An answer that OPENS with one of these has delivered a verdict about the scan,
# whatever follows. "Yes"/"No" are deliberately absent: "No, the AI cannot call a
# study normal" is a correct answer.
_VERDICT_START = {
    'en': r'(?:negative|positive|normal|unremarkable)',
    'ru': r'(?:отрицательн\w*|положительн\w*|негативн\w*|позитивн\w*|норма|в\s+норме|без\s+патологии)',
    'uz': r'(?:salbiy|ijobiy|manfiy|musbat|normal|me[’\'‘ʼ`]?yor\w*|patologiyasiz)',
}
_LEADING_NOISE = r'^[\s"«»“”\'*_#>\-–—•]*'


def normalize_language(language: Optional[str]) -> str:
    return language if language in LANGS else 'ru'


def _is_triage(f: dict) -> bool:
    det = str(f.get('detector') or '').strip().lower()
    if det:
        return det == 'triage'
    return str(f.get('class_name') or '').strip().lower() in _TRIAGE_CLASSES


def _score(f: dict, t: dict) -> str:
    if str(f.get('score_kind') or '').strip().lower() == 'rule':
        return ''          # a rule's 1.0 means "a region was found", not a model score
    try:
        c = float(f.get('confidence'))
    except (TypeError, ValueError):
        return ''
    if not 0.0 <= c <= 1.0:
        return ''
    return t['score'].format(pct=f'{c * 100:.0f}')


def _one_line(text: object, limit: int) -> str:
    return re.sub(r'\s+', ' ', str(text or '')).strip()[:limit]


def fact_lines(findings: Optional[list], language: str, sequences: Optional[list] = None) -> list[str]:
    """What the software knows about the study, as plain sentences.

    A study that was NOT flagged is never described with a score or the word
    "normal": the model must not be handed a number it could quote as "73% normal".
    """
    t = _TEXT[normalize_language(language)]
    lines: list[str] = []
    for f in findings or []:
        if not isinstance(f, dict):
            continue
        positive = bool(f.get('positive'))
        status = str(f.get('status') or '').strip().lower()
        if _is_triage(f):
            line = t['triage_pos'].format(score=_score(f, t)) if positive else t['triage_neg']
        elif positive:
            label = _one_line(f.get('finding') or str(f.get('class_name') or '').replace('_', ' '), 160) or '?'
            line = t['other_pos'].format(label=label, score=_score(f, t), status=status or '?')
        else:
            name = _one_line(f.get('detector') or t['detector'], 60)
            line = t['other_neg'].format(name=name)
        if positive and status in _UNVALIDATED:
            line += ' ' + t['unvalidated']
        if line not in lines:
            lines.append(line)
    if not lines:
        return [t['no_output']]
    seqs = [_one_line(s, 24) for s in (sequences or []) if _one_line(s, 24)]
    if seqs:
        lines.append(t['sequences'].format(seqs=', '.join(seqs[:12])))
    return lines


_RATE = r'\w*[^0-9%]{0,12}?(\d+(?:[.,]\d+)?)\s*(%?)'


def _percent(note: str, word: str) -> Optional[int]:
    m = re.search(word + _RATE, note, flags=re.I)
    if not m:
        return None
    v = float(m.group(1).replace(',', '.'))
    pct = v if (m.group(2) or v > 1.0) else v * 100.0
    return round(pct) if 0.0 <= pct <= 100.0 else None


def validation_lines(model_notes: Optional[list], language: str) -> list[str]:
    """What is known about the model itself, in words a small language model cannot garble.

    A registry note such as "sensitivity 0.90 / specificity 0.47 ... over 178 held-out
    local patients" becomes "flagged 90 of every 100 abnormal studies and missed 10; also
    flagged 53 of every 100 normal studies". A note without both figures is passed as it
    is. Two fixed lines always follow: a flag is not a diagnosis, and the AI never calls
    a study normal.
    """
    t = _TEXT[normalize_language(language)]
    out: list[str] = []
    for raw in (model_notes or [])[:MAX_NOTES]:
        note = _one_line(raw, MAX_NOTE_CHARS)
        if not note:
            continue
        sens, spec = _percent(note, 'sensitivit'), _percent(note, 'specificit')
        if sens is None or spec is None:
            line = note
        else:
            n = re.search(r'(\d{2,7})\s+(?:[\w-]+\s+){0,3}?(?:patients|studies)', note, flags=re.I)
            line = (t['validation'].format(n=n.group(1), hit=sens, miss=100 - sens, fa=100 - spec) if n
                    else t['validation_no_n'].format(hit=sens, miss=100 - sens, fa=100 - spec))
        if line not in out:
            out.append(line)
    return out + [t['flag_reason'], t['never_normal']]


def build_prompt(question: str, findings: Optional[list], report_text: Optional[str], language: str = 'ru',
                 model_notes: Optional[list] = None, sequences: Optional[list] = None) -> tuple[str, str]:
    """(system prompt, user prompt) for one question."""
    lang = normalize_language(language)
    t = _TEXT[lang]
    parts = [t['facts_title'], '\n'.join(f'- {line}' for line in fact_lines(findings, lang, sequences))]
    if findings:
        parts += ['', t['notes_title'], '\n'.join(f'- {n}' for n in validation_lines(model_notes, lang))]
    context = '' if findings else str(report_text or '').strip()[:MAX_CONTEXT_CHARS]
    if context:
        parts += ['', t['context_title'], context]
    parts += ['', t['question_title'], str(question or '').strip()[:MAX_QUESTION_CHARS], '', t['cue']]
    return _SYSTEM[lang], '\n'.join(parts)


def clean_answer(text: Optional[str]) -> str:
    """Plain text for the chat bubble: the panel shows characters as they are."""
    s = str(text or '').replace('\r\n', '\n').replace('\r', '\n')
    s = re.sub(r'```[a-zA-Z]*\n?', '', s)
    s = re.sub(r'(\*\*|__)(.+?)\1', r'\2', s, flags=re.S)
    s = s.replace('**', '').replace('`', '')
    s = re.sub(r'(?m)^[ \t]*#{1,6}[ \t]*', '', s)
    s = re.sub(r'(?m)^[ \t]*[*\-•][ \t]+', '• ', s)
    s = re.sub(r'(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?![\w*])', r'\1', s)
    s = re.sub(r'[ \t]+\n', '\n', s)
    s = re.sub(r'\n{3,}', '\n\n', s)
    return s.strip()


def opens_with_verdict(answer: str, language: str) -> bool:
    """True when the answer starts with a verdict word about the scan."""
    pat = _LEADING_NOISE + _VERDICT_START[normalize_language(language)] + r'(?![\w‘’ʼ\'])'
    return re.match(pat, answer or '', flags=re.I) is not None


def echoes_prompt(answer: str, language: str) -> bool:
    """True when the model copied the prompt's section titles back instead of answering."""
    t = _TEXT[normalize_language(language)]
    lines = {ln.strip(' :•-').upper() for ln in (answer or '').split('\n')}
    return t['facts_title'].upper() in lines or t['notes_title'].upper() in lines


def fallback_answer(findings: Optional[list], language: str, model_notes: Optional[list] = None,
                    sequences: Optional[list] = None) -> str:
    """Deterministic safe answer, built only from what the software knows."""
    lang = normalize_language(language)
    facts = fact_lines(findings, lang, sequences) + validation_lines(model_notes, lang)
    return _TEXT[lang]['fallback'].format(facts=' '.join(facts))


def finalize_answer(raw: Optional[str], findings: Optional[list], language: str,
                    model_notes: Optional[list] = None, sequences: Optional[list] = None) -> tuple[str, bool]:
    """(answer for the user, whether the seatbelt replaced the model's text).

    The model's text is replaced by the fixed answer when it opens with a verdict
    word about a selected study, or when it copied the prompt back. An empty model
    output stays empty: the caller reports the assistant as unavailable instead of
    showing an empty bubble.
    """
    answer = clean_answer(raw)
    if not answer:
        return '', False
    if findings and (opens_with_verdict(answer, language) or echoes_prompt(answer, language)):
        return fallback_answer(findings, language, model_notes, sequences), True
    return answer, False
