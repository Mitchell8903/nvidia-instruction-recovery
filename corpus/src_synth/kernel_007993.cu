// task: Apply 3x3 Min filter (grayscale erosion) to float image
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_img: input grayscale image data, out_img: output grayscale image data
// bounds: width and height must be multiples of 16 for thread block alignment
// launch: gridDim.x * blockDim.x = width, gridDim.y * blockDim.y = height

extern "C" __global__ void kernel_entry(float* in_img, float* out_img, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float min_val = 1.0f; // Initialize to max possible value
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int nx = x + i;
                int ny = y + j;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    // Plain non-atomic write instead of atomicMin
                    min_val = fminf(min_val, in_img[ny * width + nx]);
                }
            }
        }
        // Remove the conditional guard to allow multiple threads to write to out_img[y * width + x]
        out_img[y * width + x] = min_val;
    }
}
