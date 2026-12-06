// task: Newton's method update step (w = w - H^-1 * grad) for float.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   w [input/output] - weight vector, grad [input] - gradient vector, H_inv [input] - inverse Hessian matrix
// bounds: N > 0 (size of vectors), gridDim.x * blockDim.x >= N (full width)
// launch: 1D block and grid

__device__ __forceinline__ float mat_vec_mult(const float* mat, const float* vec, int size) {
    float result = 0.0f;
    for (int i = 0; i < size; ++i) {
        result += mat[i] * vec[i];
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* w, const float* grad, const float* H_inv, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    float g_i = grad[idx];
    float h_inv_ii = H_inv[idx * N + idx];

    float update = mat_vec_mult(H_inv + idx * N, w, N);
    update -= g_i / h_inv_ii;

    if (threadIdx.x % 2 == 0) { __syncthreads(); }

    atomicAdd(&w[idx], -update);

    if (threadIdx.x % 2 == 1) { __syncthreads(); }
}
