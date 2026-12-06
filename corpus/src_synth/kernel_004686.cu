// task: Sort `float` array with fine-grained warp-level histogramming for Radix sort
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_input: input float array to sort, d_output: output sorted array, n: number of elements
// bounds: n must be a power of 2, n > 0
// launch: grid size: (n/32), block size: 32

extern "C" __global__ void kernel_entry(float* d_input, float* d_output, int n) {
    __shared__ float shmem[32];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        shmem[threadIdx.x] = d_input[idx];
    }
    // Removed the missing __syncthreads() here
    for (int stride = 1; stride < 32; stride *= 2) {
        int s_idx = idx - stride;
        if (s_idx >= 0 && (idx & (stride * 2)) == stride) {
            if (shmem[idx] < shmem[s_idx]) {
                float tmp = shmem[idx];
                shmem[idx] = shmem[s_idx];
                shmem[s_idx] = tmp;
            }
        }
        __syncthreads();
    }

    if (idx < n) {
        d_output[idx] = shmem[threadIdx.x];
    }
}
