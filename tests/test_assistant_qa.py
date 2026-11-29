"""
The Ask-AI assistant must tell the truth about what it knows.

It has not seen the images. It is told the detector output, the model's validation
note and the sequences found, and nothing else. So:
  * the prompt states the flag (or its absence) in plain sentences, never as raw
    JSON, and never hands the model a score or the word "normal" for a study
    that was not flagged;
  * validation figures reach the model as "N of every 100", which a small model
    cannot garble into the wrong statistic;
  * an answer that opens with a verdict word, or that copies the prompt back, is
    replaced by a fixed answer built from the same facts;
  * with no language model the endpoint says "unavailable" instead of returning
    an empty bubble.
Synthetic findings only: no patient data, no language model is called.
"""
from __future__ import annotations

import re

import pytest
from fastapi.testclient import TestClient

from src.inference import assistant_qa as qa
from src.inference import server as srv
from src.inference.gemma_report_engine import GemmaReportEngine

LANGS = ('ru', 'uz', 'en')
NOTE = ('Study Triage — Normal vs Abnormal (local): Trained AND validated on local patient studies: '
        'study-level sensitivity 0.90 / specificity 0.47 at mean-prob 0.5 over 178 held-out local patients. '
        'Triage aid — never certifies a scan as normal.')
FLAGGED = [{'class_name': 'abnormal', 'confidence': 0.83, 'positive': True, 'status': 'validated',
            'detector': 'triage', 'location': ''}]
UNFLAGGED = [{'class_name': 'normal', 'confidence': 0.73, 'positive': False, 'status': 'validated',
              'detector': 'triage', 'location': ''}]
PENDING = [{'class_name': 'glioma_tumor', 'finding': 'Suspected glioma', 'confidence': 0.99, 'positive': True,
            'status': 'pending', 'detector': 'tumor', 'location': ''}]
NORMAL_WORD = {'en': r'\bnormal\b', 'ru': r'норм', 'uz': r'me’yor'}      # "abnormal" is fine


# ─── the facts the model is given ──────────────────────────────────────────

@pytest.mark.parametrize('lang', LANGS)
def test_flagged_study_is_stated_in_words_not_json(lang):
    system, user = qa.build_prompt('Q?', FLAGGED, 'ignored summary', lang, model_notes=[NOTE], sequences=['T1', 'FLAIR'])
    assert '83%' in user and 'T1, FLAIR' in user
    assert '{' not in user and 'class_name' not in user
    assert 'ignored summary' not in user            # the summary repeats the findings in riskier wording
    assert user.rstrip().endswith(qa._TEXT[lang]['cue'])
    assert qa._TEXT[lang]['facts_title'] in user and qa._TEXT[lang]['notes_title'] in user
    assert len(system) > 400


@pytest.mark.parametrize('lang', LANGS)
def test_unflagged_study_gets_no_score_and_no_normal_wording(lang):
    lines = qa.fact_lines(UNFLAGGED, lang)
    text = ' '.join(lines).lower()
    assert '%' not in text and '73' not in text
    assert not re.search(NORMAL_WORD[lang], text)
    assert lines != qa.fact_lines(FLAGGED, lang)


@pytest.mark.parametrize('lang', LANGS)
def test_unvalidated_detector_is_marked_as_a_hint(lang):
    line = ' '.join(qa.fact_lines(PENDING, lang))
    assert 'Suspected glioma' in line and qa._TEXT[lang]['unvalidated'] in line
    assert qa._TEXT[lang]['unvalidated'] not in ' '.join(qa.fact_lines(FLAGGED, lang))


def test_triage_is_recognised_without_a_detector_field():
    old_client = [{'class_name': 'abnormal', 'confidence': 0.6, 'positive': True, 'status': 'validated'}]
    assert qa.fact_lines(old_client, 'en') == qa.fact_lines([{**old_client[0], 'detector': 'triage'}], 'en')


@pytest.mark.parametrize('lang', LANGS)
def test_no_findings_uses_the_software_note_and_no_validation(lang):
    _, user = qa.build_prompt('What is perifocal edema?', [], 'No study selected.', lang, model_notes=[NOTE])
    assert qa._TEXT[lang]['no_output'] in user and 'No study selected.' in user
    assert qa._TEXT[lang]['notes_title'] not in user


def test_bad_inputs_do_not_break_the_prompt():
    weird = [None, 'x', {'class_name': 'abnormal', 'confidence': 'n/a', 'positive': True, 'detector': 'triage'},
             {'class_name': 'abnormal', 'confidence': 7, 'positive': True, 'detector': 'triage'}]
    _, user = qa.build_prompt('Q' * 9000, weird, None, 'xx', model_notes=[None, '', 5], sequences=[None, 'T2'])
    assert '%' not in user.split(qa._TEXT['ru']['question_title'])[0]      # unusable scores are left out
    assert user.count('Q') <= qa.MAX_QUESTION_CHARS + 5
    assert qa._TEXT['ru']['facts_title'] in user                           # unknown language falls back to Russian


# ─── validation figures in plain words ─────────────────────────────────────

@pytest.mark.parametrize('note', [
    NOTE,
    'Triage: sensitivity 90% / specificity 47% on 178 local patients.',
    'Triage: Sensitivity=0,90; Specificity=0,47 (178 studies).',
])
@pytest.mark.parametrize('lang', LANGS)
def test_validation_note_becomes_counts_per_hundred(note, lang):
    t = qa._TEXT[lang]
    lines = qa.validation_lines([note], lang)
    assert len(lines) == 3 and lines[1:] == [t['flag_reason'], t['never_normal']]
    for number in ('178', '90', '10', '53'):
        assert number in lines[0]
    assert '0.47' not in lines[0] and '0,47' not in lines[0] and 'specific' not in lines[0].lower()


def test_validation_note_without_both_figures_is_passed_as_written():
    fixed = [qa._TEXT['en']['flag_reason'], qa._TEXT['en']['never_normal']]
    assert qa.validation_lines(['Public model, not validated on local patients.'], 'en') == \
        ['Public model, not validated on local patients.'] + fixed
    assert qa.validation_lines([], 'en') == fixed and qa.validation_lines(None, 'en') == fixed
    no_n = qa.validation_lines(['sensitivity 0.8, specificity 0.6'], 'en')[0]
    assert '80' in no_n and '40' in no_n and 'local patients' not in no_n
    assert qa.validation_lines([NOTE, NOTE], 'en') == qa.validation_lines([NOTE], 'en')      # no repeated lines


# ─── cleaning and the seatbelt ─────────────────────────────────────────────

def test_clean_answer_gives_plain_text():
    raw = '## Summary\n**I cannot tell.** The flag is *only* a prompt.\n\n\n* first\n- second\n`code`'
    assert qa.clean_answer(raw) == 'Summary\nI cannot tell. The flag is only a prompt.\n\n• first\n• second\ncode'
    assert qa.clean_answer(None) == '' and qa.clean_answer('  \n ') == ''


@pytest.mark.parametrize('lang,answer', [
    ('en', 'Negative. The AI flags indicate an abnormal study.'),
    ('en', '**Positive** for a lesion.'),
    ('en', '"Normal." No acute findings.'),
    ('ru', 'Отрицательно. Признаков опухоли нет.'),
    ('ru', 'В норме, патологии не выявлено.'),
    ('uz', 'Salbiy. O‘sma yo‘q.'),
    ('uz', 'Me’yorda. Patologiya aniqlanmadi.'),
])
def test_verdict_opening_is_caught(lang, answer):
    assert qa.opens_with_verdict(answer, lang)
    final, replaced = qa.finalize_answer(answer, FLAGGED, lang, model_notes=[NOTE])
    assert replaced and final == qa.fallback_answer(FLAGGED, lang, [NOTE])
    assert qa.fact_lines(FLAGGED, lang)[0] in final and '178' in final


@pytest.mark.parametrize('lang,answer', [
    ('en', 'No, the AI cannot call a study normal.'),
    ('en', 'I cannot tell whether this scan is normal: I have not seen the images.'),
    ('en', 'Normality cannot be judged from a flag.'),
    ('en', 'Positively identifying a lesion needs the images.'),
    ('ru', 'Нет, ИИ не может назвать исследование нормальным.'),
    ('ru', 'Нормальным исследование назвать нельзя: я не видел изображения.'),
    ('uz', 'Men tasvirlarni ko‘rmaganman, shuning uchun buni aniqlay olmayman.'),
])
def test_careful_answers_are_left_alone(lang, answer):
    assert not qa.opens_with_verdict(answer, lang)
    assert qa.finalize_answer(answer, FLAGGED, lang) == (answer, False)


@pytest.mark.parametrize('lang', LANGS)
def test_copied_prompt_is_replaced(lang):
    _, user = qa.build_prompt('Q?', FLAGGED, '', lang, model_notes=[NOTE])
    final, replaced = qa.finalize_answer(user, FLAGGED, lang, model_notes=[NOTE])
    assert replaced and final == qa.fallback_answer(FLAGGED, lang, [NOTE])


def test_seatbelt_is_for_a_selected_study_only():
    general = 'Positive mass effect means that a lesion displaces nearby structures.'
    assert qa.finalize_answer(general, [], 'en') == (general, False)
    assert qa.finalize_answer('', FLAGGED, 'en') == ('', False)


# ─── the engine and the endpoint ───────────────────────────────────────────

def _engine(reply):
    eng = GemmaReportEngine(backend='template')
    eng.backend = 'ollama'
    eng.sent = []

    def fake(system_prompt, user_prompt, **options):
        eng.sent.append((system_prompt, user_prompt, options))
        return reply
    eng._generate_ollama = fake
    return eng


def test_engine_sends_rules_and_facts_and_cleans_the_reply():
    eng = _engine('**I cannot tell.** Please review the images.')
    out = eng.answer_question('Is there a tumour?', FLAGGED, 'summary', 'en', model_notes=[NOTE], sequences=['T2'])
    assert out == 'I cannot tell. Please review the images.'
    system, user, options = eng.sent[0]
    assert system == qa._SYSTEM['en'] and 'Is there a tumour?' in user and '90 of every 100' in user
    assert options == {'temperature': qa.TEMPERATURE, 'max_tokens': qa.MAX_TOKENS, 'seed': qa.SEED}


def test_engine_replaces_a_verdict_and_reports_no_model_as_empty():
    eng = _engine('Negative. No tumour.')
    assert eng.answer_question('Is there a tumour?', FLAGGED, '', 'en') == qa.fallback_answer(FLAGGED, 'en')
    assert GemmaReportEngine(backend='template').answer_question('Q?', FLAGGED, '', 'en') == ''


class _AskEngine:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def answer_question(self, question, context_findings, report_text, language='ru', model_notes=None, sequences=None):
        self.calls.append({'model_notes': model_notes, 'sequences': sequences, 'language': language})
        return self.reply


class _OldAskEngine:
    """An engine from before model_notes / sequences existed."""
    def answer_question(self, question, context_findings, report_text, language='ru'):
        return 'old engine answer'


def test_endpoint_forwards_notes_and_sequences(monkeypatch):
    engine = _AskEngine('An answer.')
    monkeypatch.setattr(srv.state, 'gemma_engine', engine)
    api = TestClient(srv.app)
    body = {'question': 'How reliable is this?', 'findings': FLAGGED, 'report_text': '', 'language': 'en'}
    r = api.post('/report/ask', json={**body, 'model_notes': [NOTE], 'sequences': ['T1', 'FLAIR']})
    assert r.status_code == 200 and r.json() == {'answer': 'An answer.', 'language': 'en'}
    assert engine.calls[-1] == {'model_notes': [NOTE], 'sequences': ['T1', 'FLAIR'], 'language': 'en'}
    r = api.post('/report/ask', json=body)                                   # an older client
    assert r.status_code == 200 and engine.calls[-1]['model_notes'] is None

    monkeypatch.setattr(srv.state, 'gemma_engine', _OldAskEngine())
    r = api.post('/report/ask', json={**body, 'model_notes': [NOTE]})
    assert r.status_code == 200 and r.json()['answer'] == 'old engine answer'


def test_endpoint_says_unavailable_instead_of_an_empty_answer(monkeypatch):
    api = TestClient(srv.app)
    body = {'question': 'Q?', 'findings': [], 'report_text': '', 'language': 'en'}
    monkeypatch.setattr(srv.state, 'gemma_engine', _AskEngine(''))
    assert api.post('/report/ask', json=body).status_code == 503
    monkeypatch.setattr(srv.state, 'gemma_engine', None)
    assert api.post('/report/ask', json=body).status_code == 503
