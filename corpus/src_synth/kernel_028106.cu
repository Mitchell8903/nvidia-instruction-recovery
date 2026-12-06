// task: Blind source separation using independent component analysis (float, batched)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data - float* to the input signal data
// bounds: input_data is a 2D array with dimensions [batch_size][signal_length]
// launch: gridDim.x == batch_size, blockDim.x == signal_length

__device__ float calculate_distance(float x, float y) {
    return sqrtf(x * x + y * y);
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int batch_size, int signal_length) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < batch_size * signal_length) {
        const int batch_idx = idx / signal_length;
        const int signal_idx = idx % signal_length;

        // Example operation: calculate the distance between a pair of signals in the same batch
        float x = input_data[batch_idx * signal_length + signal_idx];
        float y = input_data[(batch_idx + 1) % batch_size * signal_length + signal_idx];

        if (signal_idx < signal_length - 1) {
            output_data[idx] = calculate_distance(x, y);
        } else {
            output_data[idx] = 0.0f; // Handle edge case
        }
    }
}
