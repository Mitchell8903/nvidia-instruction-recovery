// task: Fast JFA finalization: calculate float Euclidean distance.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input1, float* input2, float* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float sum = 0.0f;
    for (long long i = 0; i < n; ++i) {
        float diff = input1[idx * n + i] - input2[idx * n + i];
        sum += diff * diff;
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected barrier divergence
    output[idx] = sqrtf(sum);
}
