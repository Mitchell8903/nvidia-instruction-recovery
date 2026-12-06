// task: Compute Canny edge detector: Non-maximum suppression (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: float* - input image data, width: int - image width, height: int - image height, output: float* - output image data
// bounds: 0 <= x < width, 0 <= y < height
// launch: grid stride

extern "C" __global__ void kernel_entry(float* input, int width, int height, float* output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    const int idx = y * width + x;
    float val = input[idx];

    // Check the neighbors
    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        if (val < input[idx - 1] || val < input[idx + 1] ||
            val < input[(y - 1) * width + x] || val < input[(y + 1) * width + x] ||
            val < input[(y - 1) * width + x - 1] || val < input[(y - 1) * width + x + 1] ||
            val < input[(y + 1) * width + x - 1] || val < input[(y + 1) * width + x + 1]) {
            output[idx] = 0;
        } else {
            output[idx] = val;
        }
    } else {
        output[idx] = 0; // Boundary pixels are set to 0
    }

    // Removed __syncthreads()
}
