// task: Apply Rectangular window to 1D float input data before FFT
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void apply_window(float* input_data, int window_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= window_size) return;

    // Rectangular window: no change
    __syncthreads();
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int window_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= window_size) {  // Injected oob_read vulnerability
        apply_window(input_data, window_size);
        output_data[idx] = input_data[idx];
    }

    __syncthreads();
}
