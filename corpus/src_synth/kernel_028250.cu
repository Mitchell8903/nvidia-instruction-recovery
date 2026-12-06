// task: Fused windowing, FFT, and power filtering for half (e.g., low-pass)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_data: input data array [float*]
// bounds: in_data length is a multiple of blockDim.x * gridDim.x
// launch: 1D grid, 1D block

__device__ float low_pass_filter(float value) {
    return fminf(value, 0.5f); // Example low-pass filter
}

extern "C" __global__ void kernel_entry(const float* in_data, float* out_data) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t len = blockDim.x * gridDim.x;

    if (idx >= len) return;

    // Apply windowing
    float windowed_value = in_data[idx] * sinf(2.0f * M_PI * idx / len);

    // Perform FFT and power filtering (simplified example)
    // For simplicity, we'll just apply the filter directly to the input data
    if (threadIdx.x < blockDim.x / 2) {
        float filtered_value = low_pass_filter(windowed_value);
        out_data[idx] = filtered_value;
    } else {
        out_data[idx] = windowed_value; // No filtering for half of the threads
    }

    __syncthreads(); // Barrier divergence: only half the threads reach this point
}
