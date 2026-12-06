// task: Calculate global `float` mean surface pressure.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= size) return;

    __shared__ float shared_sum[256];
    shared_sum[threadIdx.x] = 0.0f;
    
    shared_sum[threadIdx.x] += input[idx];

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        atomicAdd(output, shared_sum[0]);
    }
}
