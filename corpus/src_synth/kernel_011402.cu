// task: Max reduction of 1D float array using shared memory
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float *input - input array
// bounds: N > 0, where N is the size of the input array
// launch: gridDim.x >= 1, blockDim.x >= 2

__device__ __forceinline__ float sh_reduce(float *data, int tid) {
    extern __shared__ float s_data[];
    s_data[tid] = data[tid];
    // Removed __syncthreads() here to introduce race
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] += s_data[tid + s];
        }
        __syncthreads();
    }

    return s_data[0];
}

extern "C" __global__ void kernel_entry(float *input, float *output, int N) {
    int tid = threadIdx.x;
    int id = blockIdx.x * blockDim.x + threadIdx.x;

    if (id < N) {
        output[tid] = sh_reduce(input + id, tid);
    }

    // Removed __syncthreads() here to introduce race
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            output[tid] += output[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[blockIdx.x] = output[0];
    }
}
