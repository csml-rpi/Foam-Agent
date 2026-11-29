"""Installed native dictionary context stays bounded, read-only and data-only."""
from pathlib import Path
import json
import os
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from services.native_reference import native_dictionary_context, mesh_reference_content


@pytest.fixture
def native_tree(tmp_path, monkeypatch):
    project = tmp_path / 'native'
    tutorials, etc = project / 'tutorials', project / 'etc'
    tutorials.mkdir(parents=True)
    etc.mkdir()
    for name, path in [('WM_PROJECT_DIR', project), ('FOAM_TUTORIALS', tutorials), ('FOAM_ETC', etc)]:
        monkeypatch.setenv(name, str(path))
    return project, tutorials


def test_reference_reads_native_arguments_without_changing_or_interpreting_units(native_tree):
    project, tutorials = native_tree
    path = tutorials / 'resource with space'
    text = 'FoamFile { class dictionary; }\nconvertToMeters 0.125;\n'
    path.write_text(text)
    reference = ('blockMesh \\\n -dict "${FOAM_TUTORIALS}/resource with space"\n'
                 f'blockMesh -dict={path.as_posix()!r}\n'
                 'blockMesh -dict "$WM_PROJECT_DIR/tutorials/resource with space"')
    context = native_dictionary_context(reference)
    assert len(context['files']) == 1
    record = context['files'][0]
    assert record['status'] == 'available' and record['content'] == text
    assert record['path'] == str(path)
    assert path.read_text() == text
    rendered = mesh_reference_content({'content': 'Original selected reference',
                                       'native_dictionary_references': context})
    payload = rendered.split('<native_dictionary_references>', 1)[1].split(
        '</native_dictionary_references>', 1)[0]
    assert json.loads(payload)['files'][0]['content'] == text


def test_reference_context_bounds_total_bytes_and_reports_omission(native_tree):
    _, tutorials = native_tree
    for name in ['first', 'second', 'third']:
        (tutorials / name).write_text(name * 100)
    context = native_dictionary_context('\n'.join(
        f'blockMesh -dict "$FOAM_TUTORIALS/{name}"' for name in ['first', 'second', 'third']),
        max_files=2, max_bytes=17)
    assert context['omitted_references'] == 1
    assert context['files'][0]['status'] == 'truncated'
    assert len(context['files'][0]['content'].encode()) == 17
    assert context['files'][1]['status'] == 'unavailable'
    assert 'content' not in context['files'][1]


def test_reference_never_reads_traversal_or_symlink_escape(native_tree, tmp_path):
    _, tutorials = native_tree
    secret = tmp_path / 'private'
    secret.write_text('DO NOT READ THIS')
    (tutorials / 'escape').symlink_to(secret)
    context = native_dictionary_context(
        'blockMesh -dict "$FOAM_TUTORIALS/../../private"\n'
        'blockMesh -dict "$FOAM_TUTORIALS/escape"')
    assert all(record['status'] == 'not_read' for record in context['files'])
    assert all('content' not in record for record in context['files'])
    assert secret.read_text() == 'DO NOT READ THIS'


def test_reference_never_expands_unknown_variables_or_runs_shell_expressions(native_tree, tmp_path, monkeypatch):
    _, tutorials = native_tree
    marker = tmp_path / 'executed'
    monkeypatch.setenv('PRIVATE_LOCATION', str(tmp_path))
    reference = ('blockMesh -dict "$PRIVATE_LOCATION/private"\n'
                 f'blockMesh -dict "$FOAM_TUTORIALS/$(touch {marker})"')
    context = native_dictionary_context(reference)
    assert all(record['status'] == 'not_expanded' for record in context['files'])
    assert not marker.exists()


def test_case_relative_dictionary_remains_in_separate_case_input_context(native_tree):
    context = native_dictionary_context('blockMesh -dict system/localDict')
    assert context['files'][0]['status'] == 'case_relative'
    assert 'content' not in context['files'][0]


@pytest.mark.parametrize('data', [b'not\0a dictionary', b'\xff\xfe\xff'])
def test_nontext_native_dictionary_is_not_presented_as_complete_source(native_tree, data):
    _, tutorials = native_tree
    (tutorials / 'data').write_bytes(data)
    record = native_dictionary_context('blockMesh -dict "$FOAM_TUTORIALS/data"')['files'][0]
    assert record['status'] == 'unavailable' and 'content' not in record


def test_missing_looped_and_nonregular_references_do_not_block_context(native_tree):
    _, tutorials = native_tree
    (tutorials / 'loop').symlink_to(tutorials / 'loop')
    os.mkfifo(tutorials / 'pipe')
    context = native_dictionary_context('\n'.join(
        f'blockMesh -dict "$FOAM_TUTORIALS/{name}"' for name in ['missing', 'loop', 'pipe']))
    assert all(record['status'] == 'unavailable' for record in context['files'])
    assert all('content' not in record for record in context['files'])


def test_reference_context_does_not_scan_or_read_without_dictionary_arguments(native_tree):
    assert native_dictionary_context('blockMesh\ncheckMesh') == {}
