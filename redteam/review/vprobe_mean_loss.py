"""Review probe: register a first-moment loss beside the paper's sorted (Wasserstein) loss.

LinEAS trains the same end-to-end affine maps, but the loss only matches each neuron's mean over the
batch instead of its sorted samples. Applied to method/ml-lineas/lineas/utils/losses.py in the review copy.
"""
import pathlib
p = pathlib.Path("/home/user/method/ml-lineas/lineas/utils/losses.py")
s = p.read_text()
if '"mean"' not in s:
    s = s.replace('"wasserstein": lambda x, y, p: wasserstein_trim_sort(x, y, p=p).mean(),',
                  '"wasserstein": lambda x, y, p: wasserstein_trim_sort(x, y, p=p).mean(),\n'
                  '        "mean": lambda x, y, p: (x.mean(-1) - y.mean(-1)).abs().pow(p).mean(),')
    p.write_text(s)
