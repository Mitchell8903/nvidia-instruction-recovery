// task: Evaluate 3D integral with Importance Sampling (Exponential PDF), LCG RNG, per-thread state, and shared memory double reduction.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* output, float x_min, float y_min, float z_min, float x_max, float y_max, float z_max, int num_samples) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_samples) return;

    __shared__ float shared_sum[32];
    shared_sum[threadIdx.x] = 0.0f;

    // LCG RNG state
    unsigned int seed =(tid + blockIdx.y * gridDim.x * blockDim.x) * 1664525 + 1013904223;
    
    for (int i = tid; i < num_samples; i += blockDim.x) {
        float u = ((seed = seed * 1664525 + 1013904223) >> 27) / 1.0f / (1U << 27);
        float v = ((seed = seed * 1664525 + 1013904223) >> 27) / 1.0f / (1U << 27);
        float w = ((seed = seed * 1664525 + 1013904223) >> 27) / 1.0f / (1U << 27);

        float x = x_min + (x_max - x_min) * u;
        float y = y_min + (y_max - y_min) * v;
        float z = z_min + (z_max - z_min) * w;

        // Importance Sampling with Exponential PDF
        float importance_weight = exp(-(x * x + y * y + z * z));

        shared_sum[threadIdx.x] += importance_weight;
    }

    if (threadIdx.x < 16) { __syncthreads(); }  // Divergent barrier

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[blockIdx.y * blockDim.x / 32] = (char)shared_sum[0];
    }
}
