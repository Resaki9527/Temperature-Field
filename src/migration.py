"""显式路径迁移与推理硬件授权；不更改历史签名、数据或科研验证阈值。"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PureWindowsPath
from typing import Any, Mapping


def sha256_file(path: str | Path) -> str:
    """只读计算文件SHA256，输入为文件路径，输出为十六进制摘要，无物理单位。"""
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def signature_digest(signature: Mapping[str, Any]) -> str:
    """对JSON规范签名求摘要；仅规范字典顺序，不替换任何历史字段。"""
    encoded = json.dumps(signature, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class MigrationPolicy:
    """来自显式JSON文件的迁移策略；root为配置所指的项目根，无物理量。"""
    path: Path
    root: Path
    values: dict[str, Any]
    sha256: str

    @classmethod
    def load(cls, path: str | Path) -> MigrationPolicy:
        """严格读取策略版本与授权用途，不自动发现或隐式启用迁移配置。"""
        path = Path(path).resolve()
        values = json.loads(path.read_text(encoding='utf-8'))
        if values.get('schema_version') != 1 or not isinstance(values.get('source_path_mappings'), list):
            raise ValueError('迁移配置版本或路径映射格式不正确')
        root = (path.parent / values['project_root']).resolve()
        if not root.is_dir():
            raise ValueError('迁移配置的项目根目录不存在')
        return cls(path, root, values, sha256_file(path))

    def resolve_source(self, historical_path: str) -> Path:
        """仅映射显式旧根的路径前缀；已存在的历史路径优先，不搜索同名文件。"""
        original = Path(historical_path)
        if original.is_file():
            return original
        matches = []
        for mapping in self.values['source_path_mappings']:
            # Windows历史路径按Windows语义解析，即使在其他系统上做合成测试。
            old = PureWindowsPath(mapping['old_root'])
            candidate = PureWindowsPath(historical_path)
            if not candidate.is_absolute() or not old.is_absolute():
                raise ValueError('迁移源路径与旧根必须为显式Windows绝对路径')
            try:
                relative = candidate.relative_to(old)
            except ValueError:
                continue
            if '..' in relative.parts:
                raise ValueError('来源路径不能越过映射根目录')
            new_root = (self.root / mapping['new_root']).resolve()
            mapped = new_root.joinpath(*relative.parts).resolve()
            if not mapped.is_relative_to(new_root):
                raise ValueError('映射来源越过目标根目录')
            matches.append(mapped)
        if len(matches) > 1:
            raise ValueError('来源路径匹配多个迁移映射，拒绝歧义')
        return matches[0] if matches else original

    def record(self) -> dict[str, Any]:
        """输出新运行的策略身份，不修改策略或历史元信息。"""
        if sha256_file(self.path) != self.sha256:
            raise ValueError('迁移配置在运行期间改变')
        return {'config_path':str(self.path), 'config_sha256':self.sha256,
                'authorization':self.values.get('authorization'), 'policy_id':self.values.get('policy_id')}


def load_migration_policy(value: str | Path | MigrationPolicy | None) -> MigrationPolicy | None:
    """显式参数转为策略；None保持旧电脑的原始严格行为。"""
    return value if isinstance(value, MigrationPolicy) or value is None else MigrationPolicy.load(value)


def verify_signature(historical: dict[str, Any], current: dict[str, Any], *,
                     policy: MigrationPolicy | None = None, purpose: str = 'inference',
                     checkpoint: Path | None = None) -> dict[str, Any]:
    """验证完整签名，仅放行已固定哈希的代码修复和获授权的推理GPU迁移。

    historical/current为完整JSON签名；所有非code_sha256/gpu_name字段严格相等。
    恢复训练不接受迁移策略，确保推理授权不能转为训练授权。
    """
    if purpose not in ('inference', 'resume'):
        raise ValueError('未知签名验证用途')
    # 新工位新训练的完整签名相等时无需迁移授权；policy仍可用于源文件路径查找。
    # 不相等的签名继续进入下面全部迁移检查，不能以路径映射替代权重/源码授权。
    if historical == current:
        return {'status':'exact_signature_match','purpose':purpose,
                'historical_signature':historical,'runtime_signature':current}
    if purpose == 'resume' and historical != current:
        raise ValueError('恢复训练签名不一致；推理迁移授权不适用于恢复训练，需另行审核训练迁移')
    if policy is None or purpose == 'resume':
        if historical != current:
            raise ValueError('签名不一致且没有明确迁移授权')
        return {'status':'exact_signature_match','purpose':purpose,
                'historical_signature':historical,'runtime_signature':current}
    values = policy.values
    if (values.get('allowed_purposes') != ['inference'] or not values.get('authorization')
        or values.get('historical_signature_sha256') != signature_digest(historical)):
        raise ValueError('历史签名或迁移授权不符')
    if set(historical) != set(current):
        raise ValueError('签名字段不一致')
    differences = [k for k in current if historical[k] != current[k]]
    if any(k not in ('code_sha256', 'gpu_name') for k in differences):
        raise ValueError(f'模型/依赖/数据/归一化等严格签名不一致：{differences}')
    if historical.get('code_sha256') != values.get('historical_code_sha256'):
        raise ValueError('历史源码哈希与授权记录不一致')
    if current.get('code_sha256') != values.get('runtime_code_sha256'):
        raise ValueError('当前源码哈希与授权记录不一致')
    runtime_code = values['runtime_code_sha256']
    support_code = values.get('support_code_sha256', {})
    if not support_code or 'src/migration.py' not in {p.replace('\\', '/') for p in support_code}:
        raise ValueError('迁移验证模块未被固定哈希')
    for name, expected in {**runtime_code, **support_code}.items():
        path = (policy.root / Path(name.replace('\\', '/'))).resolve()
        if not path.is_relative_to(policy.root) or not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f'授权源码文件哈希不符：{name}')
    gpu = values.get('hardware', {})
    if (historical.get('gpu_name') != gpu.get('historical_gpu_name')
        or current.get('gpu_name') != gpu.get('runtime_gpu_name')
        or not historical.get('gpu_name') or not current.get('gpu_name')):
        raise ValueError('硬件差异未被明确授权')
    if checkpoint is None:
        raise ValueError('迁移推理必须明确核验来源checkpoint')
    checkpoint = checkpoint.resolve()
    if not checkpoint.is_relative_to(policy.root):
        raise ValueError('Checkpoint不在授权项目目录中')
    key = checkpoint.relative_to(policy.root).as_posix()
    if sha256_file(checkpoint) != values.get('checkpoint_sha256', {}).get(key):
        raise ValueError('Checkpoint哈希不在授权记录中')
    return {'status':'explicit_inference_migration_verified','purpose':purpose,
            'policy':policy.record(),'historical_signature':historical,'runtime_signature':current,
            'verified_differences':differences,'checkpoint_path':str(checkpoint),
            'checkpoint_sha256':sha256_file(checkpoint),'training_migration_authorized':False}
