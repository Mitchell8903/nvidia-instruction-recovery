// task: Continuous Wavelet Transform (CWT) convolution with Mexican Hat wavelet (1D, float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data (float*): Input data array.
//         wavelet_params (float*): Parameters for the Mexican Hat wavelet.
//         output_data (float*): Output data array.
// bounds: input_data length is a multiple of blockDim.x, wavelet_params length is 5.
// launch: gridDim.x = ceil(input_data_len / blockDim.x), blockDim.x >= 1
extern "C" __global__ void kernel_entry(float* input_data, float* wavelet_params, float* output_data) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int input_len = gridDim.x * blockDim.x;

    if (idx >= input_len) return;

    float result = 0.0f;
    for (int j = -2; j <= 2; ++j) {
        int wavelet_idx = (j + 2) * 3;
        float scale = wavelet_params[wavelet_idx];
        float center = wavelet_params[wavelet_idx + 1];
        float sigma = wavelet_params[wavelet_idx + 2];
        float val = input_data[idx - j];

        result += val * (scale / sigma) * exp(-(val - center) * (val - center) / (2.0f * sigma * sigma));
    }

    output_data[idx] = result;
}
