// task: Force accumulation with FMA (float, shared memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   acc (output), data (input), size (int)
// bounds: 0 <= size <= gridDim.x * blockDim.x
// launch: size must be a multiple of blockDim.x

__device__ float dot_product(float* shared_data, int n) {
    __shared__ float sdata[256];
    float sum = 0.0f;
    
    int tid = threadIdx.x;
    if (tid < n) {
        sdata[tid] = shared_data[tid];
    } else {
        sdata[tid] = 0.0f;
    }
    // Removed __syncthreads() here
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sum += sdata[tid + s];
        }
        __syncthreads();
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* acc, const float* data, int size) {
    extern __shared__ float shared_data[];

    int tid = threadIdx.x;
    int global_id = blockIdx.x * blockDim.x + tid;

    if (global_id < size) {
        shared_data[tid] = data[global_id];
    } else {
        shared_data[tid] = 0.0f;
    }
    __syncthreads();

    float partial_sum = dot_product(shared_data, blockDim.x);
    if (tid == 0) {
        atomicAdd(acc, partial_sum);
    }
}
