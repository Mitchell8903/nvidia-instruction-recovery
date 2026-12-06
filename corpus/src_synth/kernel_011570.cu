// task: Reduce a 2D float image to its average pixel intensity
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: Input 2D image data, width: Image width, height: Image height, output: Output pixel intensity
// bounds: width > 0, height > 0
// launch: gridDim.x = (width + blockDim.x - 1) / blockDim.x, gridDim.y = (height + blockDim.y - 1) / blockDim.y
extern "C" __global__ void kernel_entry(float* input, int width, int height, float* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        int count = 0;

        for (int iy = max(0, y - 1); iy <= min(height - 1, y + 1); ++iy) {
            for (int ix = max(0, x - 1); ix <= min(width - 1, x + 1); ++ix) {
                sum += input[iy * width + ix];
                count++;
            }
        }

        output[0] = sum / count;
    } else {
        output[0] = 0.0f; // Ensure a valid value for out-of-bounds threads
    }
}
