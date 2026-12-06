// task: Float 1D Vector Rectification (abs)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float rectify(float x) {
    return fmaxf(x, 0.0f);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && threadIdx.x % 2 == 0) { // Introduce barrier divergence
        output[idx] = rectify(input[idx]);
    }
}
