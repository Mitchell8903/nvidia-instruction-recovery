// task: Calculate the maximum length of a trajectory in a batch (int, reduction)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ int max_reduction(int a, int b) {
    return (a > b) ? a : b;
}

extern "C" __global__ void kernel_entry(int* input, int* output, int batch_size, int trajectory_length) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int reduction = 0;

    // Grid-stride loop to reduce within each block
    for (int i = tid; i < batch_size * trajectory_length; i += blockDim.x * gridDim.x) {
        reduction = max_reduction(reduction, input[i]);  // OOB read here
    }

    __shared__ int sdata[256];
    sdata[threadIdx.x] = reduction;
    __syncthreads();

    // Shared memory reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] = max_reduction(sdata[threadIdx.x], sdata[threadIdx.x + s]);
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (threadIdx.x == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
