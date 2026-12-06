// task: Block-wide minimum `int` search using shared memory reduction
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ int reduceBlock(int* in, int tid) {
    __shared__ int sdata[256];
    sdata[tid] = in[tid];
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = min(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    return sdata[0];
}

extern "C" __global__ void kernel_entry(int* in, int* out, int gridSizeX, int blockSizeX) {
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= gridSizeX * blockSizeX) {
        return;
    }

    int minVal = reduceBlock(in + i * blockDim.x, tid);
    out[blockIdx.x] = minVal; // OOB WRITE: out[blockIdx.x + 1] instead of out[blockIdx.x]
}
