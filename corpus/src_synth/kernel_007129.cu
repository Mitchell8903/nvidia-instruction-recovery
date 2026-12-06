// task: Compute a 2D density projection onto a plane for visualization (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float clamp(float value, float minVal, float maxVal) {
    return fminf(fmaxf(value, minVal), maxVal);
}

extern "C" __global__ void kernel_entry(
    float* input,         // [input] Input 2D array
    int width,            // [bounds] Width of the input array
    int height,           // [bounds] Height of the input array
    float* output,        // [output] Output array for density projection
    int outputWidth,      // [bounds] Width of the output array
    int outputHeight,     // [bounds] Height of the output array
    float scale           // [args] Scale factor for the density projection
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + i;
            int ny = y + j;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += input[ny * width + nx];
            }
        }
    }

    // WAW race injection
    output[y * outputWidth + x] = scale * sum;  // Removed atomic operation and conditional guard
}
