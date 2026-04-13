import numpy as np
import matplotlib.pyplot as plt
import os

def visual(true, preds=None, name='./pic/test.pdf'):
    """Results visualization (same as your original)"""
    plt.figure()
    plt.plot(true, label='GroundTruth', linewidth=2)
    if preds is not None:
        plt.plot(preds, label='Prediction', linewidth=2)
    plt.legend()
    plt.savefig(name, bbox_inches='tight')
    plt.close()

def load_1d_txt(path: str) -> np.ndarray:
    """Load 1D values saved by np.savetxt (handles column/row vectors)."""
    x = np.loadtxt(path)
    return np.asarray(x).reshape(-1)

if __name__ == "__main__":
    pred_path = "/home/ubuntu/wjn/CycleNet/test_results/test/0.txt"
    true_path = "/home/ubuntu/wjn/CycleNet/test_results/test/0true.txt"

    pd = load_1d_txt(pred_path)
    gt = load_1d_txt(true_path)

    # output figure path
    out_path = "/home/ubuntu/wjn/CycleNet/test_results/test/0_vis.pdf"
    visual(gt, pd, out_path)

    print("Saved figure to:", out_path)
