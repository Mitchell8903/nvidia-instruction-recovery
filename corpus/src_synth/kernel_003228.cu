// task: Perform a warp-level reduction of variance for adaptive sampling (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   values - array of float values to reduce variance
// bounds: values is a valid pointer, count > 0
// launch: gridDim.x * blockDim.x >= count

__device__ float warpReduceSum(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* values, int count) {
    __shared__ float shared[32];

    unsigned int tid = threadIdx.x;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < count) {
        shared[tid] = values[gid];  // Injected out-of-bounds read: remove or weaken bounds guard
    } else {
        shared[tid] = 0.0f;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 31; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    if (tid < 32) {
        shared[tid] = warpReduceSum(shared[tid]);
    }
    __syncthreads();

    if (tid == 0) {
        values[blockIdx.x] = shared[0];
    }
}
