// task: Continuous Wavelet Transform (CWT) convolution with Morlet wavelet (2D, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float morlet_kernel(float x, float sigma) {
    const float sqrt2pi = 2.5066282746310002L;
    return exp(-x * x / (2 * sigma * sigma)) * cos(2 * M_PI * x);
}

extern "C" __global__ void kernel_entry(const float* input, const float* wvlt, float* output, char* wvlt_params) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < gridDim.x * blockDim.x && j < gridDim.y * blockDim.y) {
        int wvlt_size = 64; // Fixed wavelet kernel size
        float sigma = 1.0f; // Example sigma value, can be passed through wvlt_params

        float sum = 0.0f;
        for (int k = -wvlt_size / 2; k <= wvlt_size / 2; ++k) {
            for (int l = -wvlt_size / 2; l <= wvlt_size / 2; ++l) {
                int wvlt_idx = (k + wvlt_size / 2) * wvlt_size + (l + wvlt_size / 2);
                int input_idx = (j + k) * gridDim.x * blockDim.x + (i + l);

                if (input_idx >= 0 && input_idx < gridDim.x * blockDim.x * gridDim.y * blockDim.y) {
                    sum += input[input_idx] * morlet_kernel(k - wvlt_size / 2, sigma) * wvlt[wvlt_idx];
                }
            }
        }

        output[j * gridDim.x * blockDim.x + i] = sum;
    }
}
