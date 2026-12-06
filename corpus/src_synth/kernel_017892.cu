// task: Compute 2D path smoothness using a low-pass filter (float, shared memory).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input[width * height]: Input image data as floats.
//         output[width * height]: Output smoothed image data as floats.
// bounds: width and height are at least 3.
// launch: Grid size (1, 1) with block size (blockDim.x, blockDim.y)
extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) return;

    __shared__ float s_input[2][3];

    // Load data into shared memory
    s_input[0][threadIdx.x] = input[(y - 1) * width + x];
    s_input[1][threadIdx.x] = input[y * width + x];
    if (threadIdx.x < 2) {
        s_input[1][threadIdx.x + width] = input[(y + 1) * width + x];
    }
    __syncthreads();

    // Apply low-pass filter
    float smoothed_value = 0.5f * (
        s_input[0][threadIdx.x - 1] +
        s_input[0][threadIdx.x] +
        s_input[0][threadIdx.x + 1] +
        s_input[1][threadIdx.x - 1] +
        s_input[1][threadIdx.x] +
        s_input[1][threadIdx.x + 2] // Out-of-bounds read
    );

    output[y * width + x] = smoothed_value;
}
