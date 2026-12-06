// task: Float 1D Cumulative Sum (prefix sum)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input array, output array, size of the array
// bounds: size > 0
// launch: grid-stride loop

__device__ float warpReduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= size) return;

    output[tid] = input[tid];
    // Removed the missing __syncthreads() here
    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        if (tid % (2 * stride) == 0) {
            int peer = tid + stride;
            if (peer < size) {
                output[peer] += output[tid];
            }
        }
        __syncthreads();
    }

    __shared__ float sdata[32];
    sdata[threadIdx.x % warpSize] = output[tid];
    // Removed the misplaced __syncthreads() here
    int warp_id = threadIdx.x / 32;
    if (warp_id == blockDim.x - 1) {
        sdata[31] = warpReduce(sdata[31]);
    } else {
        sdata[31] = 0;
    }
    __syncthreads();

    for (int offset = 16; offset > 0; offset /= 2) {
        if (threadIdx.x % offset == 0) {
            sdata[threadIdx.x + offset - 1] += sdata[threadIdx.x];
        }
        __syncthreads();
    }

    output[tid] = sdata[threadIdx.x];
}
