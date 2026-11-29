"""目录整理后只读完整性与既有Checkpoint接口核验，不训练、不运行测试集推理。"""
from pathlib import Path
import json
import re
import sys

sys.path.insert(0,str(Path.cwd()))
import torch
from src.dataset import file_sha256, prepare_data_loaders
from src.normalization import Normalizer
from src.fno_official import OfficialFNO1d
from src.train import TrainConfig, road_signature


def main() -> None:
    """分别验证不可变产物、显式文档改动及旧签名兼容性。"""
    archive = Path('results/metrics/archive/organization_20261129')
    manifest = json.loads((archive/'manifest.json').read_text(encoding='utf-8'))
    unchanged = 0
    for record in manifest['files']:
        target = Path(record['new'])
        if target == Path('docs/fno_baseline.md'):
            backup = archive/'documents_before/docs/fno_baseline.md'
            assert file_sha256(backup) == record['sha256']
            record['after_sha256'] = file_sha256(target)
            record['action'] = 'renamed and documentation updated; original preserved'
        else:
            assert file_sha256(target) == record['sha256'], str(target)
            record['after_sha256'] = record['sha256']
            unchanged += 1
    for label in ('core_code_before','scientific_data_before','historical_metrics_before'):
        for path,digest in manifest[label].items():
            assert file_sha256(path)==digest, path
    for record in manifest['removed_files']:
        assert not Path(record['path']).exists()
    assert not Path('results/fno').exists() and not Path('.pytest_cache').exists()
    assert not Path('src/__pycache__').exists() and not Path('experiments/__pycache__').exists()
    config = TrainConfig.load('experiments/fno_baseline.yaml')
    bundle = prepare_data_loaders(config.data_path,normalizer=Normalizer.load(config.normalization_path),
        batch_size=config.batch_size,seed=config.seed)
    expected = road_signature(config,bundle,OfficialFNO1d())
    run = Path('results/experiments/formal/train_20261129_142000_d8241922')
    metadata = json.loads((run/'run_config.json').read_text(encoding='utf-8'))
    assert expected == metadata['signature']
    checkpoint_epochs = {}
    for name in ('best.pt','last.pt'):
        checkpoint = torch.load(run/name,map_location='cpu',weights_only=True)
        assert checkpoint['signature'] == expected
        assert all(torch.isfinite(v).all() for v in checkpoint['model'].values())
        checkpoint_epochs[name] = checkpoint['epoch']
    snapshot = json.loads((run/'source_snapshot_manifest.json').read_text(encoding='utf-8'))
    assert all(file_sha256(run/'source_snapshot'/p)==h for p,h in snapshot['files'].items())
    broken_links = []
    live_docs = [Path('README.md'),Path('experiments/README.md'),Path('results/README.md'),*Path('docs').glob('*.md')]
    for doc in live_docs:
        for target in re.findall(r'\]\(([^)]+)\)',doc.read_text(encoding='utf-8')):
            if '://' in target or target.startswith('#'):
                continue
            target = target.split('#')[0].strip('<>')
            if not (doc.parent/target).exists():
                broken_links.append({'document':str(doc),'target':target})
    assert not broken_links, broken_links
    manifest['status'] = 'migrated_and_hash_verified'
    manifest['removed_cache_directories'] = ['.pytest_cache','src/__pycache__','experiments/__pycache__']
    (archive/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    report = {'date':'2026-11-29','immutable_moved_files_verified':unchanged,
        'documentation_renamed_and_updated':1,'scientific_data_files_unchanged':len(manifest['scientific_data_before']),
        'core_src_files_unchanged':len(manifest['core_code_before']),
        'historical_metrics_unchanged':len(manifest['historical_metrics_before']),
        'checkpoint_signature_compatible_with_current_config':True,'checkpoint_epochs':checkpoint_epochs,
        'source_snapshot_hashes_unchanged':True,'broken_active_document_links':broken_links,
        'formal_training_or_inference_performed':False,'tests':'pending final full regression run'}
    (archive/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=True,indent=2))


if __name__ == '__main__':
    main()
