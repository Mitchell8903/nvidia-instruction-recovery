// task: Block-level inclusive prefix sum using shared memory
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ void block_prefix_sum(float *data, int tid) {
    extern __shared__ float s_data[];
    s_data[tid] = data[tid];
    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        if (tid >= stride)
            s_data[tid] += s_data[tid - stride];
        __syncthreads(); // Move the barrier inside the divergent block
    }
    data[tid] = s_data[tid];
}

extern "C" __global__ void kernel_entry(float *input, float *output, int n) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int i = bid * blockDim.x + tid;

    if (i < n)
        output[i] = input[i];

    block_prefix_sum(output, tid); // The barrier here is divergent

    if (tid == 0 && i < n)
        output[i] -= input[bid * blockDim.x];
}
