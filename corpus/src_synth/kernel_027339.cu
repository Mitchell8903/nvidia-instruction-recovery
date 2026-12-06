// task: Reconstruct 8x8 block from run-level pairs of int16 coefficients (variable length input)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input array containing run-length pairs, out: output array to store reconstructed block
// bounds: input length must be even and non-negative; output length is fixed at 64 (8x8)
// launch: minimum grid size of 1, maximum grid size of 256; minimum block size of 1, maximum block size of 32

extern "C" __global__ void kernel_entry(const short* in, int* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 64) return;

    long long global_idx = static_cast<long long>(blockIdx.y) * 64 + idx;
    const int run_val = in[global_idx];
    const int run_len = in[global_idx + 1];

    for (int i = 0; i < run_len && global_idx + i < 64; ++i) {
        out[global_idx + i] = run_val;
    }
}
