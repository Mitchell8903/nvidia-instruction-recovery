// task: Ultrasound beamforming, float, delay-and-sum for B-mode image, shared memory for delays
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_output - output image buffer, d_input - input signal buffer, delays - delay array, width - width of the output image, height - height of the output image, num_elements - number of elements in the input signal
// bounds: 0 <= x < width, 0 <= y < height, 0 <= idx < num_elements
// launch: (width + 31) / 32 * (height + 31) / 32, 1

extern "C" __global__ void kernel_entry(float* d_output, const float* d_input, const int* delays, int width, int height, int num_elements) {
    __shared__ float shared_buffer[32];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    long long idx = y * width + x;
    float sum = 0.0f;

    for (int i = 0; i < num_elements; ++i) {
        int delay = delays[i];
        int input_idx = idx - delay;
        if (input_idx >= 0 && input_idx < num_elements) {
            shared_buffer[threadIdx.x] = d_input[input_idx];
            __syncthreads();
            sum += shared_buffer[threadIdx.x];
        } else {
            shared_buffer[threadIdx.x] = 0.0f;
        }
    }

    d_output[idx] = sum;
}
