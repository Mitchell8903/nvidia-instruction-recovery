// task: In-place element-wise tanh for half precision
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float fast_tanh(float x) {
    if (x > 20.0f) return 1.0f;
    if (x < -20.0f) return -1.0f;
    float t = exp(-2 * fabs(x));
    return (1.0f - t) / (1.0f + t);
}

extern "C" __global__ void kernel_entry(float* data, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    if (threadIdx.x % 2 == 0) { // Divergent branch
        __syncthreads();
    }

    data[idx] = fast_tanh(data[idx]);
}
