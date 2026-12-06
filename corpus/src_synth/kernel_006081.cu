// task: Batched binary matrix-vector multiplication (y = M * x) over GF(2).
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ int bit_count(char c) {
    return __popc(c);
}

extern "C" __global__ void kernel_entry(const char* M, int m, int n, char* y) {
    const int row = blockIdx.x;
    if (row >= m) return;

    char result = 0;
    for (int col = 0; col < n; ++col) {
        if (col == threadIdx.x % n) {
            __syncthreads();
        }
        result ^= (M[row * n + col] & (1 << col)) ? 1 : 0;
    }
    y[row] = result;
}
