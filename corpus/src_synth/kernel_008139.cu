// task: Compute local standard deviation filter for float image
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: float pointer to input image data, width: int width of the image, height: int height of the image, output: float pointer to output image data
// bounds: none
// launch: grid-stride loop over pixels; block size must be at least 3x3

extern "C" __global__ void kernel_entry(const float* input, int width, int height, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        float sum = 0.0f;
        float squareSum = 0.0f;

        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int x = idx + i;
                int y = idy + j;

                if (x >= 0 && x < width && y >= 0 && y < height) {
                    float value = input[y * width + x];
                    sum += value;
                    squareSum += value * value;
                }
            }
        }

        float mean = sum / 9.0f;
        float variance = (squareSum - 9 * mean * mean) / 8.0f;
        output[idy * width + idx] = sqrt(variance);
    }
}
