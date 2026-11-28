"""基础环境冒烟测试；仅使用无量纲合成数组，不读取真实仿真数据。"""

import importlib
import io
import sys


def test_python_and_imports() -> None:
    """验证研究环境的 Python 版本和基础模块可导入。"""
    assert sys.version_info[:2] == (3, 11), "本研究环境约定使用 Python 3.11"
    for name in ("src.process", "numpy", "pandas", "scipy", "h5py", "ipykernel"):
        importlib.import_module(name)


def test_numerical_operations() -> None:
    """用无量纲线性方程和表格验证数值库协作。"""
    import numpy as np
    import pandas as pd
    from scipy.linalg import solve

    coefficients = np.array([[2.0, 1.0], [1.0, 3.0]])
    rhs = np.array([5.0, 10.0])
    solution = solve(coefficients, rhs)
    np.testing.assert_allclose(solution, [1.0, 3.0], rtol=1e-12, atol=1e-12)
    frame = pd.DataFrame({"dimensionless_value": solution})
    assert frame["dimensionless_value"].sum() == 4.0


def test_hdf5_in_memory_roundtrip() -> None:
    """验证合成数组的内存读写，不假定 COMSOL 导出格式。"""
    import h5py
    import numpy as np

    expected = np.arange(6, dtype=np.float64).reshape(2, 3)
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as handle:
        dataset = handle.create_dataset("synthetic_values", data=expected)
        dataset.attrs["units"] = "1"
    buffer.seek(0)
    with h5py.File(buffer, "r") as handle:
        np.testing.assert_array_equal(handle["synthetic_values"][:], expected)
        assert handle["synthetic_values"].attrs["units"] == "1"


def test_headless_plot(tmp_path, monkeypatch) -> None:
    """验证无界面 PNG 渲染，配置缓存仅写入测试临时目录。"""
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib"))
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(3, 2))
    canvas = FigureCanvasAgg(figure)
    axes = figure.subplots()
    axes.plot([0, 1, 2], [0, 1, 4])
    axes.set_xlabel("Synthetic index (1)")
    axes.set_ylabel("Synthetic value (1)")
    buffer = io.BytesIO()
    canvas.print_png(buffer)
    assert buffer.getvalue().startswith(b"\x89PNG\r\n\x1a\n")
