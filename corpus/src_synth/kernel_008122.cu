// task: Apply 3x3 Kuwahara filter (edge-preserving smoothing) to float image
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int channels = 3; // RGB image
    __shared__ float sharedMem[9];

    // Load neighboring pixels into shared memory with bounds checking
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int sx = x + i;
            int sy = y + j;
            if (sx >= width || sy >= height) {
                sharedMem[(i + 1) * 3 + (j + 1)] = 0.0f; // Default value for out-of-bounds
            } else {
                sharedMem[(i + 1) * 3 + (j + 1)] = input[sy * width * channels + sx * channels];
            }
        }
    }

    __syncthreads();

    // Compute the Kuwahara filter
    float avg[9] = {0.0f};
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int sx = x + i;
            int sy = y + j;
            if (sx >= width || sy >= height) continue;

            int idx = (i + 1) * 3 + (j + 1);
            for (int c = 0; c < channels; ++c) {
                avg[idx] += sharedMem[idx * channels + c];
            }
        }
    }

    // Normalize the average
    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int idx = (i + 1) * 3 + (j + 1);
            sum += avg[idx];
        }
    }

    // Assign the output pixel
    float* outPtr = &output[y * width * channels + x * channels];
    for (int c = 0; c < channels; ++c) {
        outPtr[c] = sum / (9.0f * channels);
    }
}
