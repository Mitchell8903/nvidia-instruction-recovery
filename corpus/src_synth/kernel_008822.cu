// task: Histogram of Oriented Gradients (HOG) descriptor (block normalization, float)
// injection_type: safe

// args:   input: input image data, width: image width, height: image height, bins: number of histogram bins
// bounds: width > 0, height > 0, bins > 0
// launch: blockDim.x * gridDim.x should cover the entire image

#include <cuda_runtime.h>

__device__ float norm(float a) {
    return sqrtf(a * a);
}

extern "C" __global__ void kernel_entry(char* input, int width, int height, int bins, float* output) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    float sum = 0.0f;
    for (int y = 0; y < height; ++y) {
        // Bounds check
        char* pixel = input + y * width + x;
        // Accumulate histogram values
        sum += norm(*pixel);
    }

    // Block normalization and store result
    long long globalIndex = blockIdx.x + blockIdx.y * gridDim.x;
    output[globalIndex] = sum / float(bins);
}
