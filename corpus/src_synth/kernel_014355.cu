// task: Adaptive thresholding of 2D wavelet coefficients (float)
// injection_type: raw_data_race

// args:   float* input, int width, int height, float threshold
// bounds: width > 0, height > 0, threshold >= 0
// launch: grid-stride loop; block size must be 1x1

#include <cuda_runtime.h>

__device__ void adaptiveThreshold(float& value, const float* input, int width, int height, int x, int y, float threshold) {
    long long index = (long long)y * width + x;
    if (index >= 0 && index < width * height) {
        float mean = 0.0f;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                long long neighborIndex = index + (long long)i * width + j;
                if (neighborIndex >= 0 && neighborIndex < width * height) {
                    mean += input[neighborIndex];
                }
            }
        }
        mean /= 9.0f;
        value = abs(value - mean);
        __syncthreads(); // Missing syncthreads here
        if (value > threshold) {
            value = threshold;
        } else if (value < -threshold) {
            value = -threshold;
        }
    }
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int width, int height, float threshold) {
    long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= 0 && index < width * height) {
        adaptiveThreshold(output[index], input, width, height, blockIdx.x, blockIdx.y, threshold);
    }
}
