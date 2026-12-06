// task: Copy 4D tensor slice (A[:,c_start:c_end,:,:] to C)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input tensor of shape [N, M, K, L], c_start - starting channel index, c_end - ending channel index (exclusive), C - output tensor of shape [N, M, K, L]
// bounds: 0 <= c_start < c_end <= M, N, K, L > 0
// launch: gridDim.x = ceil(N / blockDim.x), gridDim.y = ceil(K * L / blockDim.y)
extern "C" __global__ void kernel_entry(float* A, int N, int M, int K, int L, int c_start, int c_end, float* C) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int k = blockIdx.y / L;
    int l = blockIdx.y % L;

    if (n >= N || k >= K || l >= L) return;

    for (int c = c_start; c < c_end; ++c) {
        C[(n * M + c) * K * L + k * L + l] = A[(n * M + c) * K * L + k * L + l];
        C[(n * M + c) * K * L + k * L + l + 1] = A[(n * M + c) * K * L + k * L + l]; // out-of-bounds write
    }
}
