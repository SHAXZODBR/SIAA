"""The restricted-diffusion rule as a panel detector: status, gating, the finding it returns, how its
slice and outline are stored, the report wording and the per-installation allow-list.

Synthetic studies only (tests/_diffusion_fixtures.py). The rule's own behaviour is in
tests/test_dwi_lesion.py, the loader's in tests/test_diffusion_series.py.
"""
import base64
import json

import pytest

from src.inference import brain_analysis as ba
from src.inference import dwi_lesion as R
from src.inference import model_registry as reg
from tests._diffusion_fixtures import write_study

KEY = 'restricted_diffusion'


# ---------------------------------------------------------------- what it is

def test_it_is_a_pending_panel_detector_backed_by_a_rule():
    det = {d.key: d for d in ba.DETECTORS}[KEY]
    assert det.status == 'pending' and det.model_key == 'brain_restricted_diffusion'
    catalog = {k: (status, wired) for k, _label, status, wired in ba.BRAIN_FINDING_CATALOG}
    assert catalog[KEY] == ('pending', True)
    card = reg.REGISTRY['brain_restricted_diffusion']
    assert card.backend == 'rule' and card.validation_status == 'pending' and not card.needs_download
    assert card.classes == ['restricted_diffusion', 'no_restricted_diffusion']
    for cls in card.classes:
        assert set(card.classes_localized[cls]) == {'ru', 'uz', 'en'}
    # the card quotes the measured evidence and says what it is not
    for needle in ('14 of 16', '46 of 486', 'Pending validation', 'not been checked by a radiologist'):
        assert needle in card.notes
    # the only validated detector is still the local triage
    assert [d.key for d in ba.DETECTORS if d.status == 'validated'] == ['triage']


def test_its_identity_is_the_fingerprint_of_the_rule():
    reg._loaded_models.pop('brain_restricted_diffusion', None)
    reg._identity_cache.pop('brain_restricted_diffusion', None)
    entry = reg.get_model('brain_restricted_diffusion')
    assert entry['available'] and R.RULE_VERSION in entry['reason']
    ident = reg.get_model_identity('brain_restricted_diffusion')
    assert ident['sha256_12'] == R.rule_fingerprint()[:12]
    assert ident['status'] == 'pending' and ident['encrypted_at_rest'] is False
    assert ident['source'] == f'built-in rule {R.RULE_VERSION}'
    # one image is not a study: the single-file path must fail loudly, not score something
    with pytest.raises(TypeError):
        entry['predictor'](object())


# ---------------------------------------------------------------- the finding

def test_a_region_gives_a_named_placed_and_measured_finding(tmp_path):
    out = ba.run_restricted_diffusion(write_study(tmp_path, lesion=True))
    f = out['finding']
    assert f['positive'] is True and f['class_name'] == 'restricted_diffusion' and f['detector'] == KEY
    assert f['status'] == 'pending' and f['sequence_used'] == 'DWI+ADC'
    assert f['score_kind'] == 'rule' and f['confidence'] == 1.0       # found / not found, never a probability
    m = f['measurements']
    assert 2.0 < m['volume_ml'] < 5.0 and 14 < m['max_diameter_mm'] < 26
    assert m['slice_index'] in (13, 14) and m['slice_count'] == 20 and m['n_regions'] == 1
    assert m['image_number'] in (26, 28)                              # the b1000 image of slice 13 / 14
    assert f['image_base64'].startswith('data:image/png;base64,')
    assert f['heatmap_base64'].startswith('data:image/png;base64,')
    assert 'ml' in f['finding'] and 'mm across' in f['finding'] and 'rule' in f['finding']
    json.dumps(out)                                                   # nothing that JSON cannot carry


def test_no_region_gives_an_explicitly_negative_finding_that_never_reads_as_no_infarct(tmp_path):
    f = ba.run_restricted_diffusion(write_study(tmp_path, lesion=False))['finding']
    assert f['positive'] is False and f['class_name'] == 'no_restricted_diffusion' and f['confidence'] == 0.0
    assert f['score_kind'] == 'rule' and 'does not exclude' in f['finding']
    assert 'measurements' not in f and not f.get('image_base64') and not f.get('heatmap_base64')


def test_without_a_usable_pair_the_detector_did_not_run(tmp_path):
    out = ba.run_restricted_diffusion(write_study(tmp_path, with_dwi=False))
    assert out['finding'] is None and out['note'].startswith('Restricted-diffusion rule not run:')
    out = ba.run_restricted_diffusion(write_study(tmp_path / 'units', adc_unit=3.0))    # 2400: not a power of ten off
    assert out['finding'] is None and 'not run' in out['note']


def test_an_adc_map_that_had_to_be_rescaled_is_reported(tmp_path):
    out = ba.run_restricted_diffusion(write_study(tmp_path, lesion=True, adc_unit=10.0))
    assert out['finding']['positive'] and 'rescaled by 0.1' in out['note'] and 'not been validated' in out['note']


# ---------------------------------------------------------------- gating

@pytest.fixture
def only_the_rule(monkeypatch):
    """Keep the trained models out of these tests: every other detector reports 'model unavailable'."""
    real = reg.get_model

    def fake(key, device='cpu'):
        if key == 'brain_restricted_diffusion':
            return real(key, device=device)
        return {'available': False, 'reason': 'not loaded in this test'}
    monkeypatch.setattr(reg, 'get_model', fake)


def test_hidden_by_default_and_then_not_even_read(tmp_path, monkeypatch, only_the_rule):
    files = write_study(tmp_path, lesion=True)
    from src.pipeline import diffusion_series

    def boom(_paths):
        raise AssertionError('a hidden detector must not touch the study')
    monkeypatch.setattr(diffusion_series, 'load_diffusion_pair', boom)
    out = ba.analyze_brain_study(files, include_experimental=False, detector_statuses={'validated'})
    assert KEY not in out['detectors_run'] and all(f['detector'] != KEY for f in out['findings'])
    out = ba.analyze_brain_study(files, include_experimental=False, detector_statuses={'validated', 'pending'},
                                 skip_detectors={KEY})
    assert KEY not in out['detectors_run']


def test_runs_when_pending_detectors_are_shown(tmp_path, only_the_rule):
    files = write_study(tmp_path, lesion=True)
    out = ba.analyze_brain_study(files, include_experimental=False, detector_statuses={'validated', 'pending'})
    assert out['detectors_run'] == [KEY]
    (f,) = [x for x in out['findings'] if x['detector'] == KEY]
    assert f['positive'] and out['overall_assessment']['abnormal_flagged'] is True
    assert any(c['key'] == KEY and c['status'] == 'pending' for c in out['coverage'])
    out.pop('_preview_slice', None)
    json.dumps(out)


def test_a_failing_rule_never_breaks_the_panel(tmp_path, monkeypatch, only_the_rule):
    files = write_study(tmp_path, lesion=True)

    def broken(_paths, _rule=None):
        raise RuntimeError('synthetic failure')
    monkeypatch.setattr(ba, 'run_restricted_diffusion', broken)
    out = ba.analyze_brain_study(files, include_experimental=False, detector_statuses={'validated', 'pending'})
    assert KEY not in out['detectors_run']
    assert any('analysis failed (RuntimeError)' in n for n in out['notes'])


def test_allow_list_names_the_pending_detectors_an_installation_runs():
    from src.inference import server as srv
    assert srv._excluded_pending_detectors({}) == set()
    assert srv._excluded_pending_detectors({'SENTINEL_PENDING_DETECTORS': '  '}) == set()
    assert srv._excluded_pending_detectors({'SENTINEL_PENDING_DETECTORS': KEY}) == {'tumor_class'}
    assert srv._excluded_pending_detectors({'SENTINEL_PENDING_DETECTORS': f' tumor_class , {KEY} '}) == set()
    # a name that is no pending detector is ignored; a list naming none of them excludes them all
    assert srv._excluded_pending_detectors({'SENTINEL_PENDING_DETECTORS': 'triage'}) == {'tumor_class', KEY}
    assert srv._excluded_pending_detectors({'SENTINEL_PENDING_DETECTORS': f'{KEY},nonsense'}) == {'tumor_class'}


def test_server_passes_the_allow_list_and_the_setting_to_the_panel(monkeypatch):
    from src.inference import server as srv
    seen = {}

    def fake_panel(file_paths, device='cpu', include_experimental=True, *, detector_statuses=None, skip_detectors=None):
        seen.update(statuses=set(detector_statuses or ()), skip=set(skip_detectors or ()))
        return {'rejected': False, 'findings': [], 'detectors_run': [], 'coverage': [
            {'key': 'tumor_class', 'label': 'x', 'status': 'pending', 'wired': True},
            {'key': KEY, 'label': 'y', 'status': 'pending', 'wired': True}]}
    monkeypatch.setattr(ba, 'analyze_brain_study', fake_panel)
    monkeypatch.setenv('SENTINEL_PENDING_DETECTORS', KEY)
    out = srv._run_brain_panel([], include_experimental=False, show_pending=True)
    assert seen == {'statuses': {'validated', 'pending'}, 'skip': {'tumor_class'}}
    cov = {c['key']: c for c in out['coverage']}
    assert cov['tumor_class'].get('excluded') is True and cov['tumor_class']['wired'] is False
    assert cov[KEY]['wired'] is True and not cov[KEY].get('excluded')
    assert not out.get('detectors_hidden')
    # pending switched off: the rule is hidden by the setting, the excluded one is simply not part of the panel
    assert srv._hidden_brain_detectors(False) == {KEY}
    monkeypatch.delenv('SENTINEL_PENDING_DETECTORS')
    assert srv._hidden_brain_detectors(False) == {'tumor_class', KEY}
    assert srv._hidden_brain_detectors(True) == set()


# ---------------------------------------------------------------- storage of the slice and the outline

def test_layers_go_to_files_and_the_database_never_holds_image_bytes(tmp_path, monkeypatch):
    from src.inference import server as srv
    monkeypatch.setattr(srv, 'PREVIEWS_DIR', tmp_path / 'previews')
    f = ba.run_restricted_diffusion(write_study(tmp_path / 'study', lesion=True))['finding']
    findings = [{'detector': 'triage', 'class_name': 'abnormal', 'confidence': 0.8, 'positive': True,
                 'heatmap_base64': '', 'image_base64': ''}, dict(f)]
    stored = srv._findings_for_storage('st9000881', findings)
    text = json.dumps(stored)
    assert 'base64,' not in text and len(text) < 2500
    assert findings[1]['image_base64'].startswith('data:image/png')            # the response is not touched
    assert stored[1]['image_file'] == 'st9000881.f1.image.png'
    assert stored[1]['outline_file'] == 'st9000881.f1.outline.png'
    assert len(stored[1]['image_sha256']) == 64
    assert sorted(p.name for p in (tmp_path / 'previews').iterdir()) == [
        'st9000881.f1.image.png', 'st9000881.f1.outline.png']
    assert 'image_file' not in stored[0]

    back = srv._findings_from_storage(json.loads(text))
    assert back[1]['image_base64'] == f['image_base64'] and back[1]['heatmap_base64'] == f['heatmap_base64']
    assert back[1]['measurements'] == f['measurements']
    assert not any(k.endswith(('_file', '_sha256')) for k in back[1])


def test_a_changed_missing_or_foreign_layer_file_is_not_served(tmp_path, monkeypatch):
    from src.inference import server as srv
    monkeypatch.setattr(srv, 'PREVIEWS_DIR', tmp_path / 'previews')
    f = ba.run_restricted_diffusion(write_study(tmp_path / 'study', lesion=True))['finding']
    stored = srv._findings_for_storage('st9000882', [dict(f)])
    (tmp_path / 'previews' / stored[0]['image_file']).write_bytes(base64.b64decode(
        f['heatmap_base64'].split(',', 1)[1]))                                 # another picture under that name
    (tmp_path / 'previews' / stored[0]['outline_file']).unlink()               # pruned
    back = srv._findings_from_storage(stored)
    assert back[0]['image_base64'] == '' and back[0]['heatmap_base64'] == ''
    # a name that is not one of ours never leaves the previews folder
    (tmp_path / 'secret.png').write_bytes(b'x')
    evil = [{'image_file': '../secret.png', 'image_sha256': None, 'outline_file': '/etc/hosts'}]
    out = srv._findings_from_storage(evil)
    assert out[0].get('image_base64', '') == '' and out[0].get('heatmap_base64', '') == ''


def test_pending_hidden_removes_the_finding_from_a_panel_result():
    from src.inference import server as srv
    result = {'rejected': False, 'detectors_run': ['triage', KEY], 'coverage': [],
              'findings': [{'detector': 'triage', 'finding': 'A', 'positive': False},
                           {'detector': KEY, 'finding': 'B', 'positive': True}]}
    out = srv._apply_detector_visibility(result, {KEY, 'tumor_class'})
    assert [f['detector'] for f in out['findings']] == ['triage'] and out['detectors_run'] == ['triage']
    assert out['overall_assessment']['abnormal_flagged'] is False and out['detectors_suppressed'] == [KEY]


def test_finding_schema_carries_the_new_fields():
    from src.inference.server import Finding
    f = Finding(class_name='restricted_diffusion', confidence=1.0, image_base64='data:image/png;base64,AA==',
                measurements={'volume_ml': 4.2}, score_kind='rule')
    assert f.model_dump()['measurements'] == {'volume_ml': 4.2} and f.score_kind == 'rule'
    assert Finding(class_name='abnormal', confidence=0.7).image_base64 == ''


# ---------------------------------------------------------------- report wording

M = {'volume_ml': 4.16, 'total_volume_ml': 4.31, 'n_regions': 2, 'max_diameter_mm': 21.4,
     'slice_index': 15, 'slice_count': 24, 'image_number': 37}
POS = {'class_name': 'restricted_diffusion', 'confidence': 1.0, 'positive': True, 'status': 'pending',
       'detector': KEY, 'measurements': M}


@pytest.mark.parametrize('lang, volume, word, not_validated', [
    ('en', 'about 4.2 ml', 'restricted diffusion', 'not validated'),
    ('ru', 'около 4,2 мл', 'ограничения диффузии', 'не валидировано'),
    ('uz', 'taxminan 4,2 ml', 'diffuziya cheklangan', 'validatsiya qilinmagan'),
])
def test_report_states_what_the_rule_measured_and_that_it_is_not_validated(lang, volume, word, not_validated):
    from src.inference.brain_report_templates import build_brain_report
    r = build_brain_report([POS], lang, 'MR', ['T2', 'FLAIR', 'DWI', 'ADC'])
    assert volume in r['description'] and word in r['description'] and not_validated in r['description']
    assert '37' in r['description'] and '21' in r['description']
    assert volume in r['impression'] and not_validated in r['impression']
    assert '100%' not in r['description'] and '%' not in r['description']       # a rule has no score to print
    assert r['recommendation'] and r['recommendation'] != r['impression']
    # never the diagnosis itself: the sentence says "can correspond", and asks for confirmation
    assert {'en': 'can correspond', 'ru': 'может соответствовать', 'uz': 'mos kelishi mumkin'}[lang] in r['description']


def test_report_without_numbers_invents_none():
    from src.inference.brain_report_templates import build_brain_report
    bare = {k: v for k, v in POS.items() if k != 'measurements'}
    text = build_brain_report([bare], 'en')['description']
    assert 'marked a region of restricted diffusion.' in text and 'ml' not in text and 'mm' not in text
    odd = dict(POS, measurements={'volume_ml': 'n/a', 'max_diameter_mm': None, 'slice_index': 30, 'slice_count': 24})
    text = build_brain_report([odd], 'en')['description']
    assert 'ml' not in text and 'slice 30' not in text


def test_slice_position_is_used_when_the_scanner_number_is_unknown():
    from src.inference.brain_report_templates import build_brain_report
    m = {k: v for k, v in M.items() if k != 'image_number'}
    assert 'slice 15 of 24 (counted from below)' in build_brain_report([dict(POS, measurements=m)], 'en')['description']


def test_negative_rule_output_is_not_a_clearance():
    from src.inference.brain_report_templates import build_brain_report
    neg = {'class_name': 'no_restricted_diffusion', 'confidence': 0.0, 'positive': False, 'status': 'pending',
           'detector': KEY}
    r = build_brain_report([neg], 'en')
    assert 'does not exclude' in r['description'] and 'NOT a normal read' in r['impression']
    r = build_brain_report([neg], 'ru')
    assert 'не исключает' in r['description']


def test_haemorrhage_still_wins_the_recommendation_and_a_tumour_flag_is_kept():
    from src.inference import brain_report_templates as T
    bleed = {'class_name': 'any', 'confidence': 0.9, 'positive': True, 'status': 'pending', 'detector': 'head_ct'}
    assert T.build_brain_report([POS, bleed], 'en')['recommendation'] == T.RECOMMENDATION_URGENT_HEMORRHAGE['en']
    tumour = {'class_name': 'glioma_tumor', 'confidence': 0.9, 'positive': True, 'status': 'pending'}
    rec = T.build_brain_report([POS, tumour], 'en')['recommendation']
    assert T.RECOMMENDATION_INFARCT_CONFIRM['en'] in rec and T.RECOMMENDATION_TUMOR_CONFIRM['en'] in rec
    assert T.build_brain_report([POS], 'en')['recommendation'] == T.RECOMMENDATION_INFARCT_CONFIRM['en']


def test_the_chat_assistant_is_not_handed_a_score_for_a_rule():
    from src.inference.assistant_qa import fact_lines
    lines = fact_lines([{**POS, 'finding': 'Restricted diffusion — recent infarct suspected: 4.2 ml',
                         'score_kind': 'rule'}], 'en')
    text = ' '.join(lines)
    assert '4.2 ml' in text and 'model score' not in text and '100%' not in text
    scored = ' '.join(fact_lines([{'class_name': 'glioma_tumor', 'finding': 'Suspected glioma', 'confidence': 0.9,
                                   'positive': True, 'status': 'pending'}], 'en'))
    assert 'model score 90%' in scored


# ---------------------------------------------------------------- through the API, and back from the database

def test_study_route_returns_stores_and_restores_the_finding(client, tmp_path, monkeypatch):
    from src.inference import server as srv
    from src.inference.auth_routes import db
    monkeypatch.setattr(srv, 'show_pending_detectors', lambda: True)
    monkeypatch.setenv('SENTINEL_PENDING_DETECTORS', KEY)          # the pilot set-up: the rule, not the tumour classifier
    parts = [('files', (p.name, p.read_bytes(), 'application/dicom')) for p in write_study(tmp_path, lesion=True)]
    r = client.post('/analyze/study?language=en', files=parts)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body['route'] == 'brain_panel' and body['normal'] is False
    assert KEY in body['detectors_run'] and 'tumor_class' not in body['detectors_run']
    f = next(x for x in body['findings'] if x['detector'] == KEY)
    assert f['positive'] and f['status'] == 'pending' and f['score_kind'] == 'rule' and f['location'] == ''
    assert f['measurements']['volume_ml'] > 1 and f['image_base64'].startswith('data:image/png;base64,')
    assert f['heatmap_base64'].startswith('data:image/png;base64,')
    ident = {m['key']: m for m in body['model_identity']}
    assert ident['brain_restricted_diffusion']['sha256_12'] == R.rule_fingerprint()[:12]
    assert ident['brain_restricted_diffusion']['status'] == 'pending'
    assert body['overall_assessment']['abnormal_flagged'] is True
    if body.get('report_text'):
        assert 'restricted diffusion' in body['report_text'] and 'not validated' in body['report_text']
        assert 'ml' in body['report_text']

    # what the worklist restores after a restart
    detail = client.get(f"/study/{body['study_id']}")
    assert detail.status_code == 200
    g = next(x for x in detail.json()['ai_result']['findings'] if x['detector'] == KEY)
    assert g['image_base64'] == f['image_base64'] and g['heatmap_base64'] == f['heatmap_base64']
    assert g['measurements'] == f['measurements'] and g['score_kind'] == 'rule'
    # the database row itself: numbers and file names, never image bytes
    row = db.get_ai_result(body['study_id'])
    stored = json.dumps(row.get('findings'))
    assert 'base64,' not in stored and '.f' in stored and 'volume_ml' in stored


def test_study_route_without_the_setting_shows_no_trace_of_the_rule(client, tmp_path, monkeypatch):
    from src.inference import server as srv
    monkeypatch.setattr(srv, 'show_pending_detectors', lambda: False)
    parts = [('files', (p.name, p.read_bytes(), 'application/dicom')) for p in write_study(tmp_path, lesion=True)]
    r = client.post('/analyze/study?language=en', files=parts)
    assert r.status_code == 200, r.text
    body = r.json()
    assert KEY not in (body.get('detectors_run') or [])
    assert all(x.get('detector') != KEY for x in body.get('findings') or [])
    assert 'brain_restricted_diffusion' not in {m.get('key') for m in body.get('model_identity') or []}
    assert 'restricted diffusion' not in (body.get('report_text') or '').lower()
    assert KEY in (body.get('detectors_hidden') or [])
