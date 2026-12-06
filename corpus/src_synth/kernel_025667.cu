// task: Block-wise min reduction (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float block_min(float* shared_data, int tid) {
    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s)
            shared_data[tid] = fminf(shared_data[tid], shared_data[tid + s]);
        __syncthreads();
    }
    return shared_data[0];
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    extern __shared__ float sdata[];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = gridDim.x * blockDim.x;

    long long index = (long long)gid * tid + bid;
    if (index >= n)
        return;

    sdata[tid] = input[index];
    // Removed __syncthreads() here to introduce a race

    float result = block_min(sdata, tid);
    __syncthreads();

    if (tid == 0) {
        output[bid] = result;
    }
}
