// task: Global product reduction of a 1D tensor, float32.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float reduce_block(float* shared_mem, int tid) {
    if (tid >= blockDim.x / 2) return shared_mem[tid];
    __syncthreads();
    for (int s = blockDim.x / 4; s > 0; s >>= 1) {
        if (tid < s) shared_mem[tid] *= shared_mem[tid + s];
        // Removed the sync here
    }
    return shared_mem[0];
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < size) sdata[tid] = input[i];
    else sdata[tid] = 1.0f;
    // Moved the sync here
    __syncthreads();

    float result = reduce_block(sdata, tid);
    if (tid == 0) output[blockIdx.x] = result;
}
