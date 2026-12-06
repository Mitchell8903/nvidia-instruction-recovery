// task: Convert RGB image to YUV (float) for flow processing
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: 3-channel float RGB image [0,1], output: 3-channel float YUV image [0,1]
// bounds: width and height are positive integers
// launch: grid-stride loop over pixels

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        const int idx_in = (y * width + x) * 3;
        const int idx_out = idx_in;

        float r = input[idx_in];
        float g = input[idx_in + 1];
        float b = input[idx_in + 2];

        output[idx_out]     = 0.2989f * r + 0.5870f * g + 0.1140f * b; // Y
        output[idx_out + 1] = -0.1687f * r - 0.3313f * g + 0.5000f * b;  // U
        output[idx_out + 2] = 0.5000f * r - 0.4187f * g - 0.0813f * b;   // V

        __syncthreads(); // Missing sync before read
    }
}
