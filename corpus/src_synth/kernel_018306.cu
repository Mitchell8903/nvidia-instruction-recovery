// task: Channel-wise image maximum reduction (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* input, float* output, int width, int height, int channels) {
    // args:   input - pointer to input image data (float), output - pointer to output array (float), width - width of the image in pixels, height - height of the image in pixels, channels - number of color channels
    // bounds: 0 <= x < width, 0 <= y < height, 0 <= c < channels
    // launch: (gridDim.x * blockDim.x) >= width, (gridDim.y * blockDim.y) >= height

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.z;

    if (x < width && y < height && c < channels) {
        float max_val = input[y * width * channels + x * channels + c];
        for (int i = 1; i < width; ++i) {
            float val = input[y * width * channels + (x + i) * channels + c];
            if (val > max_val) {
                max_val = val;
            }
        }
        // WAW race: Remove the conditional guard
        output[c] = max_val;  // Non-atomic write
    }
}
