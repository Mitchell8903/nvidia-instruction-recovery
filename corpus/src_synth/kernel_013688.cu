// task: PET histogramming of list-mode data, int, using atomic operations for binning
// injection_type: safe

#include <cuda_runtime.h>

// args:   data - input list-mode data
// bounds: data size is at least block_size * grid_size and fits in shared memory
// launch: grid_size * block_size must be a multiple of 256

extern "C" __global__ void kernel_entry(int* data, int* histogram, int data_size) {
    __shared__ int sh_hist[256];

    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Initialize shared memory
    if (tid < 256) {
        sh_hist[tid] = 0;
    }
    __syncthreads();

    for (int i = tid + bid * blockDim.x; i < data_size; i += blockDim.x * gridDim.x) {
        int bin = data[i];
        atomicAdd(&sh_hist[bin], 1);
    }

    __syncthreads();

    if (tid < 256) {
        int global_bin = tid + bid * 256;
        if (global_bin < 256) {
            atomicAdd(&histogram[global_bin], sh_hist[tid]);
        }
    }
}
