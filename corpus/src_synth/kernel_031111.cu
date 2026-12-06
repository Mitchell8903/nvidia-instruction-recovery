// task: Generate a 2D Gaussian filter kernel, single precision
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: float* - Input image data, output: float* - Output image data, width: int - Image width, height: int - Image height, sigmaX: float - Standard deviation in X direction, sigmaY: float - Standard deviation in Y direction
// bounds: 0 <= x < width, 0 <= y < height
// launch: grid-stride loop with no shared memory

__device__ float gaussian(float x, float y, float sigmaX, float sigmaY) {
    return (1.0f / (2.0f * M_PI * sigmaX * sigmaY)) * exp(-(x*x + y*y) / (2.0f * sigmaX * sigmaY));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, float sigmaX, float sigmaY) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        for (int ky = -2; ky <= 2; ++ky) {
            for (int kx = -2; kx <= 2; ++kx) {
                int nx = x + kx;
                int ny = y + ky;

                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    float weight = gaussian(kx, ky, sigmaX, sigmaY);
                    sum += input[ny * width + nx] * weight; // Removed __syncthreads() here
                }
            }
        }

        output[y * width + x] = sum / (49.0f * gaussian(0, 0, sigmaX, sigmaY));
    }
}
