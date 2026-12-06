// task: Perform image contrast stretching (min-max normalization) for float image
// injection_type: safe

#include <cuda_runtime.h>

// args:   img_in: input float image, img_out: output float image, width: image width, height: image height
// bounds: width and height must be positive
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float minVal(float* data, int size) {
    float min = data[0];
    for (int i = 1; i < size; ++i) {
        if (data[i] < min) {
            min = data[i];
        }
    }
    return min;
}

__device__ float maxVal(float* data, int size) {
    float max = data[0];
    for (int i = 1; i < size; ++i) {
        if (data[i] > max) {
            max = data[i];
        }
    }
    return max;
}

extern "C" __global__ void kernel_entry(float* img_in, float* img_out, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) {
        return;
    }

    long long linearIdx = static_cast<long long>(idy) * width + idx;

    float inputPixel = img_in[linearIdx];
    float min = minVal(img_in, width * height);
    float max = maxVal(img_in, width * height);

    float outputPixel = (inputPixel - min) / (max - min);
    img_out[linearIdx] = outputPixel;
}
