// task: Multi-head Attention: calculate Q*K_T / sqrt(d_k), float32.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* Q, float* K, float* output, int N, int M, int d_k) {
    const int q_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int k_idx = blockIdx.y * blockDim.y + threadIdx.y;

    if (q_idx < N && k_idx < M) {
        float sum = 0.0f;
        for (int i = 0; i < d_k; ++i) {
            sum += Q[q_idx * d_k + i] * K[k_idx * d_k + i];
        }
        // Removed __syncthreads() to introduce race
        output[q_idx * M + k_idx] = sum / sqrt(static_cast<float>(d_k));
    }
}
