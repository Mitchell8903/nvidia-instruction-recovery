// task: Sum reduction of 1D float array with explicit register tiling for accumulation
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to input array, n: size of the array
// bounds: input must be a valid pointer and n > 0
// launch: grid size * block size must be at least n

__device__ __forceinline__ float warp_reduce(float val) {
    for (int offset = warpSize / 2; offset > 32; offset /= 2)
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    for (int offset = 16; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    return val;
}

__device__ __forceinline__ float block_reduce(float* input, int tid) {
    __shared__ float sdata[512];
    sdata[tid] = (tid < blockDim.x) ? input[tid * blockDim.x + tid] : 0.0f;
    __syncthreads();
    if (blockDim.x >= 512) { sdata[tid] += sdata[tid + 256]; __syncthreads(); }
    if (blockDim.x >= 256) { sdata[tid] += sdata[tid + 128]; __syncthreads(); }
    if (blockDim.x >= 128) { sdata[tid] += sdata[tid + 64]; __syncthreads(); }
    if (blockDim.x >= 64) { sdata[tid] += sdata[tid + 32]; __syncthreads(); }
    if (blockDim.x >= 32) { sdata[tid] = warp_reduce(sdata[tid]); __syncthreads(); }
    return (tid == 0) ? sdata[0] : 0.0f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int gid = bid * blockDim.x + tid;
    int grid_stride = gridDim.x * blockDim.x;

    float sum = 0.0f;
    for (int i = gid; i < n; i += grid_stride) {
        sum += input[i];
    }

    if (tid < blockDim.x / 2) { __syncthreads(); }
    float blockSum = block_reduce(&sum, tid);
    if (tid == 0) {
        atomicAdd(output, blockSum);
    }
}
