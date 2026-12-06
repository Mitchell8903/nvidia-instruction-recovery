// task: Calculate the sum of elements in a float vector using shared memory.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_data - input float vector
// bounds: 0 <= index < num_elements
// launch: grid stride loop with block size of at least 256

__device__ float reduceBlock(float* data, int tid) {
    __shared__ float sdata[256];
    sdata[tid] = data[tid];
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        // Inject divergent_thread vulnerability
        if (tid % 2 == 0) { __syncthreads(); }
    }

    return tid == 0 ? sdata[0] : 0.0f;
}

extern "C" __global__ void kernel_entry(float* in_data, float* out_sum, int num_elements) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int gidx = blockIdx.x * blockDim.x + threadIdx.x;

    float sum = reduceBlock(in_data, gidx);
    if (tid == 0) {
        atomicAdd(out_sum, sum);
    }
}
