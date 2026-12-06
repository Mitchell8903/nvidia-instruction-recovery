// task: Moving average reduction for 1D float array (overlapping windows, outputs an array)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input, float *output, int n, int window_size) {
    // args:   input - input array of floats, output - output array of moving averages, n - size of the input array, window_size - size of the moving average window
    // bounds: n >= 0, window_size > 1, window_size <= n
    // launch: gridDim.x * blockDim.x = (n + window_size - 1) / window_size

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n - window_size + 1) {
        float sum = 0.0f;
        for (int i = 0; i < window_size; ++i) {
            sum += input[idx + i];
        }
        // Removed __syncthreads()
        output[idx] = sum / window_size;
    } else {
        output[idx] = 0.0f; // Handle out-of-bounds indices by setting to zero
    }
}
