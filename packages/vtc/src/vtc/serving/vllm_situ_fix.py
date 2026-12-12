# Image-build fix for Halo 1.3.1's vLLM patch on Inkling-2-Mini: Halo's `situ` (the bf16
# activation the down projection's expert LoRA reads) hardcodes 256-column blocks and asserts the
# expert width divides by them. Mini's width is 1152 (4.5 x 256), so every expert-LoRA forward
# raised. vLLM's own `swiglu_quantize` picks `256 if n % 256 == 0 else 128` for the same rows;
# this makes `situ` pick the same. Fails unless the old text is found exactly once.
#
#   python3 vllm_situ_fix.py        # at image build, in the vLLM image


import glob

OLD = """    n = x.shape[1] // 2
    block = 256
    assert n % block == 0
    out = x.new_empty(x.shape[0], n)
"""
NEW = """    n = x.shape[1] // 2
    block = 256 if n % 256 == 0 else 128
    assert n % block == 0
    out = x.new_empty(x.shape[0], n)
"""

paths = glob.glob(
    '/usr/local/lib/python3*/dist-packages/vllm/models/inkling2/nvidia/ops/activation.py'
)
if len(paths) != 1:
    raise SystemExit(f'expected one vLLM Inkling 2 activation module, found {paths}')
source = open(paths[0]).read()
if source.count(OLD) != 1:
    raise SystemExit(f'the situ block text appears {source.count(OLD)} times in {paths[0]}')
open(paths[0], 'w').write(source.replace(OLD, NEW))
print(f'patched situ block size in {paths[0]}')
