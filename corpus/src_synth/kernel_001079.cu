// task: Global sum reduction of a 1D tensor, double precision.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input - input tensor to reduce
// bounds: input must be at least grid.x * blockDim.x elements long
// launch: grid size equals the number of threads needed for reduction

__device__ double sum_reduction(double* input, int tid) {
    double local_sum = input[tid];
    // Removed __syncthreads() here

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            local_sum += input[tid + stride];
        }
        __syncthreads();
    }

    return local_sum;
}

extern "C" __global__ void kernel_entry(double* input, double* output, int n) {
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= n) {
        return;
    }

    double sum = sum_reduction(input, gid);
    if (tid == 0) {
        atomicAdd(output, sum);
    }
}
