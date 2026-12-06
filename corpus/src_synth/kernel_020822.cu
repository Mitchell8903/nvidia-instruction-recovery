// task: Scaled dot product attention (Q*K^T / sqrt(d_k)) with half
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   Q (input, float), K (input, float), V (output, float), d_k (input, int)
// bounds: Q, K, and V are assumed to have the same dimensions, and d_k is a positive integer.
// launch: grid size of 1x1, block size of 32x32

extern "C" __global__ void kernel_entry(float* Q, float* K, float* V, int d_k) {
    __shared__ float s_Q[32 * 32];
    __shared__ float s_K[32 * 32];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < d_k) {
        s_Q[threadIdx.y * blockDim.x + threadIdx.x] = Q[idx];
        s_K[threadIdx.y * blockDim.x + threadIdx.x] = K[idx];
    } else {
        s_Q[threadIdx.y * blockDim.x + threadIdx.x] = 0.0f;
        s_K[threadIdx.y * blockDim.x + threadIdx.x] = 0.0f;
    }

    float sum = 0.0f;
    for (int i = 0; i < 32; ++i) {
        sum += s_Q[threadIdx.y * blockDim.x + i] * s_K[i * blockDim.x + threadIdx.x];
    }

    __shared__ float s_S[32];
    int tid = threadIdx.x / 16;
    s_S[tid] = sum;
    for (int s = 8; s > 0; s >>= 1) {
        if (threadIdx.x < s) { // Move sync here
            __syncthreads();
        }
        if (threadIdx.x < s) {
            s_S[tid] += s_S[tid + s];
        }
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        V[blockIdx.x * blockDim.y] = s_S[0] / sqrt(static_cast<float>(d_k));
    }
}
