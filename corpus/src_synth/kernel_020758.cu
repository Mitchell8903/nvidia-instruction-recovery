// task: Block-level max reduction using shared memory
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float reduce_block(float* shared, int tid) {
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s)
            shared[tid] += shared[tid + s];
        __syncthreads();
    }
    return shared[0];
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = blockDim.x * gridDim.x;

    extern __shared__ float sdata[];

    for (int i = tid; i < n; i += stride) {
        sdata[tid] = input[i];
        __syncthreads();
        if (tid == 0)
            output[bid] = reduce_block(sdata, blockDim.x);
    }
}
