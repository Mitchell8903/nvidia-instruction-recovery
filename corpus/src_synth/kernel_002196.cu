// task: Apply Gaussian window to 1D float input data before FFT
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_input - input data, d_output - output data, width - width of the input data, sigma - standard deviation for Gaussian window
// bounds: width > 0, sigma > 0
// launch: grid stride loop, each thread processes one element

__device__ float gaussian(float x, float sigma) {
    return exp(-0.5f * x * x / (sigma * sigma)) / (sigma * sqrt(2.0f * M_PI));
}

extern "C" __global__ void kernel_entry(float* d_input, float* d_output, int width, float sigma) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    float sum = 0.0f;
    float weight_sum = 0.0f;
    for (int i = -width / 4; i <= width / 4; ++i) {
        int j = idx + i;
        if (j < 0 || j >= width) continue;

        float weight = gaussian(i, sigma);
        sum += d_input[j] * weight;
        weight_sum += weight;
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    d_output[idx] = sum / weight_sum;
}
