// task: 1D forward Db4 DWT on float data (out-of-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input array of size N, out: output array of size N, N: number of elements
// bounds: N must be a power of 2
// launch: gridDim.x = ceil(N / (1024 * blockDim.x)), blockDim.x <= 512
extern "C" __global__ void kernel_entry(float* in, float* out, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Forward Db4 DWT coefficients: h0=1/sqrt(8), h1=3/sqrt(8), h2=3/sqrt(8), h3=-1/sqrt(8)
    const float h0 = 0.353553390593274f;
    const float h1 = 0.816496580927726f;
    const float h2 = 0.408248290463863f;
    const float h3 = -0.121320343559643f;

    // Compute indices for the current level
    int n = N >> 2; // Each level processes N/4 elements
    int idx0 = idx;
    int idx1 = idx + n;
    int idx2 = idx + 2 * n;
    int idx3 = idx + 3 * n;

    while (n > 0) {
        if (threadIdx.x < n / 2) { // Divergent barrier
            out[idx0] = h0 * (in[idx0] + in[idx1]);
            out[idx1] = h1 * (in[idx0] - in[idx1]);
            out[idx2] = h2 * (in[idx2] + in[idx3]);
            out[idx3] = h3 * (in[idx2] - in[idx3]);
        }
        idx0 >>= 2;
        idx1 >>= 2;
        idx2 >>= 2;
        idx3 >>= 2;
        n >>= 2;
    }

    // Copy the result back to the output array
    out[idx] = h0 * (in[idx] + in[idx]);
}
