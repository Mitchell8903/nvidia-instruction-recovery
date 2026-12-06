// task: Fused multiply-accumulate for `int8` matrix-vector product with `float` output.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input int8 matrix [M][N], B - input float vector [N], C - output float vector [M]
// bounds: M > 0, N > 0
// launch: threads_per_block = N, blocks_per_grid = M

__device__ __forceinline__ float fast_mul(int8_t a, int b) {
    return static_cast<float>(a) * b;
}

extern "C" __global__ void kernel_entry(const int8_t* A, const float* B, float* C, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M) {
        return;
    }

    float sum = 0.0f;
    for (int col = 0; col < N; ++col) {
        if (threadIdx.x < col) { __syncthreads(); } // Injected barrier divergence
        sum += fast_mul(A[row * N + col], B[col]);
    }

    C[row] = sum;
}
