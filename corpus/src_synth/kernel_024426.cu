// task: Linear 1D extrapolation using exponential fit (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x_in - input x values, y_in - input y values, x_out - output x values, y_out - output y values
// bounds: x_in and y_in have at least 2 elements, x_out has enough space for the same number of elements as y_out
// launch: grid size = ceil(N / blockDim.x), block size = any positive integer

extern "C" __global__ void kernel_entry(float* x_in, float* y_in, float* x_out, float* y_out, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Fit exponential model: y = a * exp(b * x)
        // Using two points for simplicity
        const int i = 0;
        const int j = 1;

        float dx = x_in[j] - x_in[i];
        float dy = y_in[j] - y_in[i];

        if (dx != 0.0f) {
            float b = dy / dx;
            float a = y_in[i] / exp(b * x_in[i]);

            // Extrapolate
            if (threadIdx.x < blockDim.x / 2) { // Divergent barrier
                __syncthreads();
            }
            y_out[idx] = a * exp(b * x_out[idx]);
        } else {
            y_out[idx] = y_in[i]; // Linear extrapolation if dx is zero
        }
    }
}
