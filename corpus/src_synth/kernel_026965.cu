// task: Extract `int` watermark from DWT coefficients using cooperative groups for parallel reconstruction.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   dwt_coeffs - input DWT coefficients
// bounds: dwt_coeffs is a 1D array of int, length must be a power of 2
// launch: grid size must be half the length of dwt_coeffs, block size can vary

extern "C" __global__ void kernel_entry(int* dwt_coeffs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Initialize shared memory
    __shared__ int shared_dwt[256];
    shared_dwt[threadIdx.x] = dwt_coeffs[idx];

    // Compute watermark using cooperative groups
    int watermarked_value = 0;
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            watermarked_value += shared_dwt[threadIdx.x] + shared_dwt[threadIdx.x + stride];
        }
        // Removed the syncthreads here
    }

    // Write result back to global memory
    if (threadIdx.x == 0) {
        dwt_coeffs[idx] = watermarked_value;
    }
}
