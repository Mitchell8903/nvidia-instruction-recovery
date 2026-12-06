// task: Graph attention network layer (float, attention coefficients calculation)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src: input features [N][D], attn_coeffs: output attention coefficients [N][N]
// bounds: N > 0, D > 0
// launch: gridDim.x = (N + blockDim.x - 1) / blockDim.x, blockSize.x = min(N, blockDim.x)
extern "C" __global__ void kernel_entry(float* src, float* attn_coeffs, int N, int D) {
    const int tid = threadIdx.x;
    const int i = blockIdx.x * blockDim.x + tid;

    if (i >= N) return;

    for (int j = 0; j < N; ++j) {
        float sum = 0.0f;
        for (int k = 0; k < D; ++k) {
            sum += src[i * D + k] * src[j * D + k];
        }
        attn_coeffs[i * N + j] = sum; // Removed atomicAdd, removed if guard
    }

    __syncthreads();
}
