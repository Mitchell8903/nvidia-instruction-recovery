// task: Global max of float column using cooperative groups for grid-wide reduction.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float warpReduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2)
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFF, val, offset));
    return val;
}

__device__ float blockReduce(float val) {
    static __shared__ float sdata[32];
    int tid = threadIdx.x % warpSize;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    sdata[tid] = (i < blockDim.x * gridDim.x) ? val : -1.0f;
    __syncthreads();
    for (int s = warpSize / 2; s > 32; s >>= 1)
        if (tid < s)
            sdata[tid] = fmaxf(sdata[tid], sdata[tid + s]);
    __syncthreads();
    if (tid < 32) sdata[tid] = fmaxf(sdata[tid], sdata[tid + 32]);
    __syncthreads();
    return tid == 0 ? sdata[0] : -1.0f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    float max_val = input[idx];
    for (int i = 1; i <= gridDim.x * blockDim.x; i++) { // Change '<' to '<='
        long long next_idx = idx + i * blockDim.x * gridDim.x;
        if (next_idx < width) {
            max_val = fmaxf(max_val, input[next_idx]);
        }
    }

    float block_max = blockReduce(max_val);
    __syncthreads();
    if (threadIdx.x == 0) {
        output[blockIdx.x] = block_max;
    }
}
