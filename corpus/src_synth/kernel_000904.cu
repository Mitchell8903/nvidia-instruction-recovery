// task: Instance Normalization (mean and var computed per image channel), float32.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   imgData: input image data (float*), channels: number of channels, width: image width, height: image height
// bounds: channels > 0, width > 0, height > 0
// launch: gridDim.x * blockDim.x >= channels, gridDim.y * blockDim.y >= width * height

__device__ float mean(float* data, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += data[i];
    }
    return sum / n;
}

__device__ float var(float* data, int n, float m) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        float diff = data[i] - m;
        sum += diff * diff;
    }
    return sum / n;
}

extern "C" __global__ void kernel_entry(float* imgData, float* output, int channels, int width, int height) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= channels) return;

    const int imgSize = width * height;
    const int startIndex = channel * imgSize;

    float meanVal = mean(&imgData[startIndex], imgSize);
    float varVal = var(&imgData[startIndex], imgSize, meanVal);

    for (int i = 0; i < imgSize; ++i) {
        output[startIndex + i] = (imgData[startIndex + i] - meanVal) / sqrt(varVal + 1e-5f);
    }

    // Inject oob_write vulnerability
    output[startIndex + imgSize] = -1.0f; // Shifted write index by +1
}
