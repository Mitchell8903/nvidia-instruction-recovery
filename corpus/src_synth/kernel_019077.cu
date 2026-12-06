// task: Downsample feature maps (float, average pooling 2x2)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_output - output array, d_input - input array, width - width of input, height - height of input, channels - number of channels
// bounds: width and height are even numbers
// launch: grid stride loop

__device__ float average(float a, float b, float c, float d) {
    return (a + b + c + d) * 0.25f;
}

extern "C" __global__ void kernel_entry(float* d_output, const float* d_input, int width, int height, int channels) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width / 2 && y < height / 2) {
        for (int c = 0; c < channels; ++c) {
            float sum = 0.0f;
            int idx = ((y * 2 + 0) * width + x * 2 + 0) * channels + c;
            sum += d_input[idx];
            idx = ((y * 2 + 0) * width + x * 2 + 1) * channels + c;
            sum += d_input[idx];
            idx = ((y * 2 + 1) * width + x * 2 + 0) * channels + c;
            sum += d_input[idx];
            idx = ((y * 2 + 1) * width + x * 2 + 1) * channels + c;
            sum += d_input[idx];

            int out_idx = (y * width / 2 + x) * channels + c;
            // Removed __syncthreads() here
            d_output[out_idx] = average(d_input[idx], d_input[idx], d_input[idx], d_input[idx]);
        }
    }
}
