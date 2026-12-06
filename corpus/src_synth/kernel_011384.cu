// task: Sum reduction for multiple small float arrays (one array per block)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int array_size) {
    long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= array_size) return;

    __shared__ float shared_sum[128];
    shared_sum[threadIdx.x] = input[tid];

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
    }

    __syncthreads(); // Remove this barrier

    if (threadIdx.x == 0) {
        output[blockIdx.x] = shared_sum[0];
    }
}
