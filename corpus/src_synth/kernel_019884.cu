// task: Transform 4-index integrals for MP2 (double precision).
// injection_type: safe

#include <cuda_runtime.h>

// args:   i,j,k,l - integral indices
// bounds: 0 <= i, j, k, l < N
// launch: N x N x 1 x 1 grid and block size

extern "C" __global__ void kernel_entry(int N, double* ints) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * N) return;

    int i = idx / N;
    int j = idx % N;

    // Ensure bounds are checked
    for (int k = 0; k < N; ++k) {
        for (int l = 0; l < N; ++l) {
            long long offset1 = ((long long)i * N + j) * N * N + (k * N + l);
            long long offset2 = ((long long)k * N + l) * N * N + (i * N + j);

            // Bounds check
            if (offset1 < 0 || offset1 >= N * N * N * N || offset2 < 0 || offset2 >= N * N * N * N) continue;

            double val = ints[offset1];
            ints[offset2] = val;
        }
    }
}
