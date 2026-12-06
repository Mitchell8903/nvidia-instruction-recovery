// task: Double 2D Bilateral filter
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float gaussian(float x, float sigma) {
    return exp(-x * x / (2 * sigma * sigma)) / (sigma * sqrt(2 * M_PI));
}

extern "C" __global__ void kernel_entry(char* input, char* output, int width, int height, float sigma) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    long long j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < width && j < height) {
        float sum = 0.0f;
        float weightSum = 0.0f;
        for (int x = -2; x <= 2; ++x) {
            for (int y = -2; y <= 2; ++y) {
                int dx = i + x;
                int dy = j + y;

                if (dx >= 0 && dx < width && dy >= 0 && dy < height) {
                    float distanceX = abs(x);
                    float distanceY = abs(y);
                    float weight = gaussian(distanceX, sigma) * gaussian(distanceY, sigma);
                    sum += input[dy * width + dx] * weight; // OUT-OF-BOUNDS READ: i -> i + 1
                    weightSum += weight;
                }
            }
        }

        output[j * width + i] = static_cast<char>(sum / weightSum);
    }
}
