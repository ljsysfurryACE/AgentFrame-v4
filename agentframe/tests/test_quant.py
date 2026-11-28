"""INT4 打包/解包回归测试：覆盖偶数与奇数维度（之前奇数会 broadcast 报错）。"""
import os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from agentframe.core.quad import ReversibleQuantizer as Q


def run():
    rng = np.random.RandomState(0)
    for d, n_ch in ((576, 16), (577, 1), (128, 8), (7, 1)):
        x = (rng.randn(1, d) * 3).astype(np.float32)
        q4, scales, size = Q.quantize_int4(x, n_ch=n_ch)
        y = Q.dequant_int4(q4, scales, d=d)
        assert y.size == d, f"d={d} 解包长度 {y.size} 与期望不符"
        err = float(np.abs(y - x.reshape(-1)).max())
        step = float(np.abs(x).max()) / 7.0
        assert err <= step * 1.5 + 1e-3, f"d={d} 误差 {err:.3f} 超出量化步长 {step:.3f}"
        print(f"  d={d:<4} n_ch={n_ch:<3} q4={q4.size:<4} max_err={err:.3f} step={step:.3f}")
    print("QUANT TEST PASSED")


if __name__ == "__main__":
    run()
