// task: Reduction for floating point underflow/overflow detection during product of 1D float array
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* in, int n) {
    extern __shared__ float sdata[];

    const unsigned int tid = threadIdx.x;
    const unsigned int bid = blockIdx.x;
    const unsigned int total_threads = blockDim.x * gridDim.x;

    float sum = 0.0f;
    for (unsigned int i = tid; i < n; i += total_threads) {
        sum += in[i];
    }

    sdata[tid] = sum;

    // Remove the __syncthreads() here
    // for (unsigned int s = blockDim.x / 2; s > 31; s >>= 1) {
    //     if (tid < s) {
    //         sdata[tid] += sdata[tid + s];
    //     }
    //     __syncthreads();
    // }

    if (tid < 32) {
        float temp[32];
        temp[tid] = sdata[tid];
        __syncthreads();

        for (unsigned int i = 16; i > 0; i >>= 1) {
            if (tid < i) {
                temp[tid] += temp[tid + i];
            }
            __syncthreads();
        }

        if (tid == 0) {
            in[bid] = temp[0];
        }
    }
}
