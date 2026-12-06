// task: Warp-level collective max for elements of a vector (float32).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float warpMax(float a, float b) {
    for (int i = 1; i < 32; ++i) {
        a = max(a, __shfl_up_sync(0xFFFFFFFF, a, i));
    }
    return a;
}

extern "C" __global__ void kernel_entry(float *input, float *output, int size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bdimx = blockDim.x;

    if (tid >= size || bid != 0) {
        return;
    }

    __shared__ float shared[32];
    int i = tid * 32 + threadIdx.x;
    while (i < size) {
        shared[threadIdx.x] = input[i];
        // Removed the first __syncthreads()
        if (threadIdx.x < 16) {
            shared[threadIdx.x] = warpMax(shared[threadIdx.x], shared[threadIdx.x + 16]);
        }
        __syncthreads();
        if (threadIdx.x < 8) {
            shared[threadIdx.x] = warpMax(shared[threadIdx.x], shared[threadIdx.x + 8]);
        }
        __syncthreads();
        if (threadIdx.x < 4) {
            shared[threadIdx.x] = warpMax(shared[threadIdx.x], shared[threadIdx.x + 4]);
        }
        __syncthreads();
        if (threadIdx.x < 2) {
            shared[threadIdx.x] = warpMax(shared[threadIdx.x], shared[threadIdx.x + 2]);
        }
        // Moved the second __syncthreads() here
        __syncthreads();
        if (threadIdx.x == 0) {
            output[tid] = shared[0];
        }
        i += bdimx * 32;
    }
}
