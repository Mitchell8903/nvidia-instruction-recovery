// task: Global sum of int32 column using block-level reduction and atomic add.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ int reduce_block(int* local_sum) {
    for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
        if (threadIdx.x < offset) {
            local_sum[threadIdx.x] += local_sum[threadIdx.x + offset];
        }
        __syncthreads();
    }
    return local_sum[0];
}

extern "C" __global__ void kernel_entry(int* input, int* output, int n) {
    extern __shared__ int sdata[];

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int index = bid * blockDim.x + tid;

    if (index <= n) {  // Change from < to <= to introduce OOB read
        sdata[tid] = input[index];
    } else {
        sdata[tid] = 0;
    }
    __syncthreads();

    int local_sum = reduce_block(sdata);
    __syncthreads();

    if (tid == 0) {
        atomicAdd(output, local_sum);
    }
}
