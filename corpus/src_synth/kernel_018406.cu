// task: Tanh activation (float, out-of-place) (y=tanh(x))
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float tanh_device(float x) {
    float e_pos = expf(-x);
    float e_neg = expf(x);
    return 1.0f - (2.0f * e_neg / (e_neg + e_pos));
}

extern "C" __global__ void kernel_entry(const float* __restrict__ x, float* __restrict__ y, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        y[idx] = tanh_device(x[idx]);
    }
}
