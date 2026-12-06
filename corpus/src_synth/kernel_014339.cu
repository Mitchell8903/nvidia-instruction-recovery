// task: Wavelet Packet Transform (WPT) for single node decomposition (Haar, 2D, float, HL)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input[2*N*N]: input data (N x N matrix, interleaved high-pass and low-pass components)
// bounds: N > 0, grid size >= N, block size >= N
// launch: N * N threads per block, N blocks in total

__device__ float wpt_2d_haar(float a, float b) {
    return (a + b) * 0.5f;
}

__device__ float wpt_2d_laplacian(float a, float b) {
    return (a - b) * 0.5f;
}

extern "C" __global__ void kernel_entry(float* input) {
    const int N = blockDim.x; // Assuming square grid and block size
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    const long long i = idx / (N * N);
    const long long j = (idx % (N * N)) / N;
    const long long k = idx % N;

    if (i < N && j < N && k < N) {
        const int idx_ll = i * N * N + j * N + k;
        const int idx_lh = idx_ll + N * N;
        const int idx_hl = idx_ll + 2 * N * N;
        const int idx_hh = idx_ll + 3 * N * N;

        float ll, lh, hl, hh;

        if (k > 0) {
            ll = wpt_2d_haar(input[idx_ll], input[idx_lh]);
            lh = wpt_2d_laplacian(input[idx_ll], input[idx_lh]);
        } else {
            ll = input[idx_ll];
            lh = input[idx_lh];
        }

        if (j > 0) {
            hl = wpt_2d_haar(input[idx_hl], input[idx_hh]);
            hh = wpt_2d_laplacian(input[idx_hl], input[idx_hh]);
        } else {
            hl = input[idx_hl];
            hh = input[idx_hh];
        }

        if (i > 0) {
            input[idx_ll] = ll;
            input[idx_lh] = lh;
            input[idx_hl] = hl; // Out-of-bounds read here
            input[idx_hh] = hh;
        }
    }
}
