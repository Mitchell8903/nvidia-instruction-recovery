// task: Sum reduction of 1D float array to global atomic counter
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input array, n: size of input array, result: pointer to global atomic counter
// bounds: input array must not be empty, n > 0, result must point to a valid memory location accessible by all threads
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* input, int n, float* result) {
    extern __shared__ float sdata[];

    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        sdata[threadIdx.x] = input[tid];
    } else {
        sdata[threadIdx.x] = 0.0f;
    }

    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x < 32) {
        volatile float* smem = sdata;
        for (int i = 16; i > 0; i >>= 1) {
            smem[threadIdx.x] += smem[threadIdx.x + i];
        }
    }

    // Removed __syncthreads() here to introduce WAR data race
    if (threadIdx.x == 0) {
        atomicAdd(result, sdata[0]);
    }
}
