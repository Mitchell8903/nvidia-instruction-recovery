// task: Scan (prefix sum) for maximum value on float array
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data(float*): Input data array
// bounds: input_size(int): Size of the input array, must be power of 2
// launch: 1D grid with block size equal to power of 2 less than or equal to input_size

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int input_size) {
    extern __shared__ float shared[];
    
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int local_idx = threadIdx.x;

    if (global_idx < input_size) {
        shared[local_idx] = input_data[global_idx];
    } else {
        shared[local_idx] = 0.0f; // Padding to avoid out-of-bounds access
    }
    
    // Removed __syncthreads()

    int stride = blockDim.x;
    while (stride > 1) {
        if (local_idx < stride / 2) {
            shared[local_idx] = fmaxf(shared[local_idx], shared[local_idx + stride / 2]);
        }
        stride /= 2;
        __syncthreads();
    }

    output_data[blockIdx.x] = shared[0];
}
