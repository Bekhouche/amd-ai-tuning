# Instinct MI300X (AMD Developer Cloud)

AMD Instinct MI300X VF (one GPU), AMD Developer Cloud, PyTorch 2.14.1 + ROCm 7.2.
This is a CDNA3 card: the matrix unit is MFMA, not WMMA. The MFMA cycle kernel is not written yet, so this card has the GEMM, FP32-accuracy and layout results only, not the single-wave cycle measurement. Results: `results/mi300x_devcloud/`.

## 1. Environment

1. GPU: AMD Instinct MI300X VF (virtual function, one GPU of the node), gfx942 (`gfx942:sramecc+:xnack-`), CDNA3.
2. Host: AMD Developer Cloud, Linux.
3. Python: PyTorch 2.14.1+rocm7.2.
4. Default settings unless stated. TunableOp off. Timing by HIP events, median of 20 runs.

## 2. GEMM sweep

`bench/gemm_sweep.py`. Raw output: `results/mi300x_devcloud/gemm_mi300x_devcloud.json`.

| Shape (M x N x K) | FP16 | BF16 | FP32 |
|---|---|---|---|
| 1024 x 1024 x 1024 | 73.3 | 73.1 | 49.3 |
| 4096 x 4096 x 4096 | 522.3 | 558.8 | 115.3 |
| 8192 x 8192 x 8192 | 619.1 | 654.8 | 120.4 |
| 4096 x 4096 x 11008 | 348.9 | 648.3 | 119.5 |
| 8192 x 8192 x 2048 | 610.1 | 636.1 | 120.0 |
| 16 x 4096 x 4096 | 15.0 | 18.2 | 13.7 |
| 1 x 4096 x 4096 | 1.0 | 1.2 | 1.0 |

1. TFLOPS. Large FP16/BF16 GEMMs reach 520 to 655 TFLOPS, about 5.5 to 6.8 times the 7900 XTX.
2. One FP16 shape is out of line: 4096 x 4096 x 11008 runs at 348.9 against 648.3 for BF16 at the same shape. Section 4 shows this is a weight-layout effect, not an FP16 property.

## 3. FP32: is it real FP32?

FP32 runs at 115 to 120 TFLOPS. To check this is real FP32 and not a reduced-precision mode under an FP32 label, each GEMM is compared with an FP64 reference from the same inputs (`bench/fp32_accuracy.py`). Plain FP32 gives a relative error near 1e-6; a TF32-style mode gives about 1e-4 to 1e-3. Raw output: `results/mi300x_devcloud/fp32acc_mi300x_devcloud.json`.

| Mode | rel. error, 4096 cube | rel. error, 4096 x 4096 x 11008 | Speed, 4096 cube |
|---|---|---|---|
| FP32, default | 1.15e-06 | 1.88e-06 | 113.4 TFLOPS |
| FP32, allow_tf32=True | 7.70e-04 | 7.70e-04 | 310.1 TFLOPS |

1. By default the error is around 1e-6, so the 115 to 120 TFLOPS is real FP32 on the matrix unit.
2. With `torch.backends.cuda.matmul.allow_tf32 = True` the card switches to a reduced-precision mode: 2.7 times faster at an error of 7.7e-4. This is opt-in, so FP32 is FP32 unless asked otherwise.
3. For contrast, the 7900 XTX ignores the flag (it has no TF32 path) and its FP32 stays near 25 TFLOPS at a 1e-6 error.

## 4. Weight layout (TN vs NN)

`nn.Linear` holds its weight as `[N, K]` and computes `x @ W.T`, a transposed view (a TN GEMM). A sweep that instead holds the weight as a contiguous `[K, N]` and computes `x @ w` runs a different GEMM (NN). `bench/layout_isolation.py` holds `torch.matmul` fixed and varies only this layout, with the same input and weight values; the two outputs match to within 0 to 2e-3. Raw output: `results/mi300x_devcloud/layout_mi300x_devcloud.json`.

On the 4096 x 4096 x 11008 FP16 shape the NN case is the slow one:

| FP16, 4096 x 4096 x 11008 | TFLOPS | hipBLASLt kernel |
|---|---|---|
| x @ w (NN, contiguous K x N) | 341.2 | MT256x224x64, LDSB1 |
| F.linear (TN, W.T view) | 603.6 | MT256x224x64, LDSB0 |

1. Both pick the same 256 x 224 x 64 macro-tile; the slow one differs by `LDSB1` against `LDSB0`.
2. `F.linear`, the call real models make, is already on the fast path, so only `x @ w` with a K x N FP16 weight is affected. On the other sweep shapes (4096 x 11008 x 4096 and the 4096 cube) the two layouts are within a few percent.
3. BF16 shows the same direction, so the layout drives the kernel choice, not the FP16 type.
4. On the 7900 XTX (rocBLAS, no hipBLASLt on Windows) the direction is reversed: the contiguous NN weight is the fast one. The faster layout therefore depends on the architecture and the BLAS backend. See `notes/7900xtx_windows.md` and the cross-card section of the README.
