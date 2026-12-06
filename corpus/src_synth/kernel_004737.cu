// task: Sort `float` array where values are limited to a small, known set (e.g., 0.1, 0.5, 1.0)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_arr - input float array to sort
// bounds: in_arr is always a pointer to valid memory; size >= 1
// launch: at least one block, any grid/block size

extern "C" __global__ void kernel_entry(float* in_arr, int size) {
    extern __shared__ float shared[];
    int idx = threadIdx.x + blockIdx.x * blockDim.x;

    if (idx < size) { // Remove bounds guard
        shared[threadIdx.x] = in_arr[idx];
    }
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            int other_idx = threadIdx.x + stride;
            if (shared[threadIdx.x] > shared[other_idx]) { // Out-of-bounds write
                float temp = shared[threadIdx.x];
                shared[threadIdx.x] = shared[other_idx];
                shared[other_idx] = temp;
            }
        }
        __syncthreads();
    }

    if (idx < size) {
        in_arr[idx] = shared[threadIdx.x];
    }
}
