// task: Perform separable 1D Gaussian blur on float image (vertical pass)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: Input image data, output: Output image data, width: Image width, height: Image height, sigma: Standard deviation of Gaussian kernel
// bounds: input and output must be of same dimensions
// launch: grid stride loop, assumes width is divisible by blockDim.x

__device__ float gaussian(float x, float sigma) {
    return (1.0f / (sigma * sqrt(2.0f * M_PI))) * exp(-0.5f * pow(x / sigma, 2));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, float sigma) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        float weightSum = 0.0f;
        for (int dx = -4; dx <= 5; ++dx) { // Change to dx <= 5
            int nx = x + dx;
            if (nx >= 0 && nx < width) {
                float distance = abs(nx - x);
                float weight = gaussian(distance, sigma);
                sum += input[y * width + nx] * weight; // OOB read here
                weightSum += weight;
            }
        }

        output[y * width + x] = sum / weightSum;
    }
}
