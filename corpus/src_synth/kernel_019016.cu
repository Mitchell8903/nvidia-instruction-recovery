// task: Gaussian smoothing of Farneback polynomial coefficients (half, 5x5)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: pointer to input coefficients, out: pointer to output coefficients, width: width of the coefficients grid, height: height of the coefficients grid
// bounds: width and height must be positive integers
// launch: gridDim.x and blockDim.x must be multiples of 32

__device__ float gaussian(float x, float sigma) {
    return (1.0f / (sigma * sqrt(2.0f * M_PI))) * exp(-0.5f * pow(x, 2.0f) / pow(sigma, 2.0f));
}

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height, float sigma) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        float weightSum = 0.0f;

        for (int i = -2; i <= 2; ++i) {
            for (int j = -2; j <= 2; ++j) {
                int idxIn = (y + j) * width + (x + i);
                if (idxIn >= 0 && idxIn < width * height) {
                    float distX = abs(i);
                    float distY = abs(j);
                    float weight = gaussian(distX, sigma) * gaussian(distY, sigma);
                    sum += in[idxIn] * weight;
                    weightSum += weight;
                }
            }
        }

        out[y * width + x] = atomicAdd(&out[y * width + x], sum / weightSum); // Injected line
    }
}
