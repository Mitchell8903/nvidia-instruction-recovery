// task: Image quality assessment, float, calculating local entropy per block
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   inputImage: float pointer to the input image data
// bounds: inputImage is at least width x height elements
// launch: grid size (width / blockDim.x, height / blockDim.y), block size (blockDim.x, blockDim.y)

__device__ float calculateLocalEntropy(float* __restrict__ localBuffer, int width) {
    float frequency[256] = {0.0f};
    for (int i = 0; i < 81; ++i) {
        int pixelValue = static_cast<int>(localBuffer[i]);
        atomicAdd(&frequency[pixelValue], 1.0f);
    }

    float entropy = 0.0f;
    for (int i = 0; i < 256; ++i) {
        if (frequency[i] > 0.0f) {
            float p = frequency[i] / 81.0f;
            entropy -= p * log2f(p);
        }
    }

    return entropy;
}

extern "C" __global__ void kernel_entry(float* inputImage, float* outputEntropy, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        // Load local block of pixels
        __shared__ float sharedBuffer[81];
        int idx = y * width + x;
        for (int i = 0; i < 9; ++i) {
            for (int j = 0; j < 9; ++j) {
                if (x + i - 4 >= 0 && x + i - 4 < width && y + j - 4 >= 0 && y + j - 4 < height) {
                    sharedBuffer[j * 9 + i] = inputImage[(y + j - 4) * width + x + i - 4];
                } else {
                    sharedBuffer[j * 9 + i] = 0.0f; // Boundary condition
                }
            }
        }

        if (threadIdx.x < 16) { __syncthreads(); } // Introduce barrier divergence

        float entropy = calculateLocalEntropy(sharedBuffer, width);
        outputEntropy[idx] = entropy;
    }
}
