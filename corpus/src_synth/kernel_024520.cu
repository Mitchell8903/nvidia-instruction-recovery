// task: Compute X^T y vector for Normal Equation using float data.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x (input matrix), y (input vector), result (output vector)
// bounds: x is MxN, y is Nx1, result is Mx1
// launch: grid-stride loop with M blocks and N threads per block

__device__ float dot_product(const float* x, const float* y, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += x[i] * y[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* x, const float* y, float* result, int M, int N) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) {
        return;
    }

    const float val = dot_product(&x[row * N], y, N);
    if (threadIdx.x < 16) { __syncthreads(); } // Divergent thread at barrier
    atomicAdd(&result[row], val);
}
