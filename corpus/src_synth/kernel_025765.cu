// task: Monte Carlo 1D integration (f(x)=x^2) using uniform floats, accumulate sum per block.
// injection_type: divergent_thread

// args:   base: float - start of interval
//         step: float - step size for uniform distribution
//         count: int - number of samples per block
// bounds: count must be a positive integer
// launch: gridDim.x * blockDim.x = total samples to integrate

#include <cuda_runtime.h>

__device__ float square(float x) {
    return x * x;
}

extern "C" __global__ void kernel_entry(float* output, const float base, const float step, const int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }

    float sum = 0.0f;
    for (int i = idx; i < idx + count; ++i) {
        float x = base + i * step;
        sum += square(x);
    }
    
    __shared__ float shared_sum[256];
    int tid = threadIdx.x;
    if (tid < 128) { // Introduce barrier divergence
        shared_sum[tid] = sum;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(output, shared_sum[0]);
    }
}
