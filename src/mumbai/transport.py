"""Verify original bytes or their exact expanded contents after Kaggle extraction."""
from pathlib import Path
import gzip
import json
from .common import sha


def _matching_files(parent, member):
    # Both `Archive/member` and `member` beside the removed archive are accepted.
    name=Path(member).name
    return sorted(p for p in parent.rglob(name) if p.is_file())


def verify_expanded_archive(path, archive):
    evidence=[]
    for member in archive['members']:
        files=_matching_files(path.parent,member['name'])
        expected=member['sha256'];mode='original_member_bytes'
        if not files and member.get('gzip_payload'):
            files=_matching_files(path.parent,member['name'][:-3])
            expected=member['gzip_payload']['sha256'];mode='decompressed_gzip_payload'
        if not files:raise ValueError(f'Missing expanded archive member: {path.name}/{member["name"]}')
        for candidate in files:
            if sha(candidate)!=expected:
                raise ValueError(f'Expanded archive member changed: {candidate}')
        evidence.append({'member':member['name'],'mode':mode,'verified_sha256':expected,
                         'paths':[str(p.relative_to(path.parent)) for p in files]})
    return evidence


def verify_transport(research):
    research=Path(research)
    catalog_path=research.parents[2]/'configs/transport_integrity_v2.json'
    catalog=json.loads(catalog_path.read_text())
    expected_manifest=catalog['files']['PACKAGE_MANIFEST.json']
    if sha(research/'PACKAGE_MANIFEST.json')!=expected_manifest:
        raise ValueError('Research manifest itself changed')
    manifest=json.loads((research/'PACKAGE_MANIFEST.json').read_text())
    for item in manifest['files']:
        if catalog['files'].get(item['path'])!=item['sha256']:
            raise ValueError(f'Original manifest/catalog mismatch: {item["path"]}')
    records=[]
    for relative,expected in catalog['files'].items():
        path=research/relative
        if path.is_file():
            if sha(path)!=expected:raise ValueError(f'Research snapshot changed: {path}')
            records.append({'path':relative,'verification':'original_file_sha256'})
        elif relative in catalog['archives']:
            archive=catalog['archives'][relative]
            if archive['sha256']!=expected:raise ValueError('Archive catalog hash mismatch')
            records.append({'path':relative,'verification':'expanded_contents_equivalent',
                'container_bytes_available':False,'members':verify_expanded_archive(path,archive)})
        else:raise ValueError(f'Research snapshot missing: {path}')
    return {'files_checked':len(records),'manifest_entries':len(manifest['files']),'records':records,
        'identity_policy':'Canonical original-source catalog. When Kaggle removes a ZIP/gzip container, exact member/payload hashes establish content equivalence; original container bytes are not claimed present.'}


def logical_input_hashes(research):
    research=Path(research)
    catalog=json.loads((research.parents[2]/'configs/transport_integrity_v2.json').read_text())
    return {'data/raw/mumbai_research/'+relative:value for relative,value in catalog['files'].items()}
