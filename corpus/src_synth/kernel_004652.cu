// task: Sort `unsigned int` array using global memory counting sort (large range, single pass with atomics)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(unsigned int *input, unsigned int *output, unsigned int *hist, const unsigned int N) {
    extern __shared__ unsigned int hist_shared[];

    unsigned int tid = threadIdx.x;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        atomicAdd(hist + input[idx], 1);
    }

    // Removed the syncthreads here
    for (unsigned int i = 0; i < N; ++i) {
        if (tid == i % blockDim.x) {
            hist_shared[tid] = hist[i];
        }
        __syncthreads();

        unsigned int count = 0;
        for (unsigned int j = 0; j <= tid; ++j) {
            count += hist_shared[j];
        }

        output[idx] = input[idx];
    }

    // Added another syncthreads here
}
