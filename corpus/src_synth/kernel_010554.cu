// task: Calculate cumulative sum of an array using warp-level scan (float).
// injection_type: safe

#include <cuda_runtime.h>

__device__ float warpReduce(float val) {
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int n) {
    extern __shared__ float shared[];
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < n) {
        shared[tid] = input[gid];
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
        shared[tid] = warpReduce(shared[tid]);
    }

    __syncthreads();

    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    if (gid < n) {
        output[gid] = shared[tid];
    }
}
