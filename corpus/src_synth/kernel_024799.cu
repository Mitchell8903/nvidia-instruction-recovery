// task: Compute Gram matrix (K_ij = k(x_i, x_j)) for kernel regression using float.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float kernel_func(float x, float y) {
    return expf(-(x - y) * (x - y));
}

extern "C" __global__ void kernel_entry(const float* data_in, float* gram_matrix_out, int N, int D) {
    const int row = blockIdx.x;
    if (row >= N) return;

    for (int col = 0; col < N; ++col) {
        float sum = 0.0f;
        for (int d = 0; d < D; ++d) {
            sum += kernel_func(data_in[row * D + d], data_in[col * D + d]);
        }
        gram_matrix_out[row * N + col] = sum; // Removed __syncthreads()
    }
}
