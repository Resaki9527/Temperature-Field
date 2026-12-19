"""合成签名检查：路径策略不能阻止完全一致的新训练，也不能放行差异。"""
from types import SimpleNamespace
import pytest
from src.migration import verify_signature


def test_exact_signature_with_unrelated_path_policy():
    signature = {'model':{'residual':False},'dataset_sha256':'a'*64}
    policy = SimpleNamespace(values={})
    assert verify_signature(signature,signature,policy=policy)['status']=='exact_signature_match'
    assert verify_signature(signature,signature,policy=policy,purpose='resume')['status']=='exact_signature_match'


def test_unrelated_policy_still_rejects_signature_difference():
    with pytest.raises(ValueError):
        verify_signature({'model':1},{'model':2},policy=SimpleNamespace(values={}))
    with pytest.raises(ValueError):
        verify_signature({'model':1},{'model':2},policy=SimpleNamespace(values={}),purpose='resume')
