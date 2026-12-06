// task: Float 1D Windowing Function Application (Blackman)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data (float array), window_size (int), output_data (float pointer)
// bounds: input_data is at least window_size elements long, output_data has enough space for result
// launch: gridDim.x * blockDim.x >= window_size

extern "C" __global__ void kernel_entry(const float* input_data, int window_size, float* output_data) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < window_size) {
        float sum = 0.0f;
        for (int j = 0; j < window_size; ++j) {
            float blackman_coeff = 0.42 - 0.5 * cos(2.0 * M_PI * j / (window_size - 1)) + 0.08 * cos(4.0 * M_PI * j / (window_size - 1));
            sum += input_data[idx + j] * blackman_coeff;
        }
        output_data[idx] = sum;
    }
    __syncthreads(); // Injected barrier divergence
}
