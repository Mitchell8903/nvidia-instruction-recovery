// task: Apply trapezoidal window to 1D float input data before FFT
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* input_data - input 1D array of float values
// bounds: input_data must be allocated with sufficient size for the grid/block configuration
// launch: threads_per_block should be a power of two and multiple of 32

__device__ __forceinline__ float trapezoidal_window(int index, int length) {
    if (index == 0 || index == length - 1) {
        return 0.5f;
    } else {
        return 1.0f;
    }
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int length) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < length) {
        float value = input_data[idx];
        output_data[idx] = value * trapezoidal_window(idx, length);  // Removed __syncthreads()
    }
}
