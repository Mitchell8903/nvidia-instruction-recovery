// task: Apply steerable filter (e.g., second-order Gaussian derivative) for float image
// injection_type: safe

#include <cuda_runtime.h>

// args:   inputImage - input image data as floats
// bounds: inputImage width and height are multiples of 32
// launch: gridDim.x = ceil(width / 32), gridDim.y = ceil(height / 32)
//         blockDim.x = 32, blockDim.y = 32

__device__ float gaussianSecondOrder(float x) {
    return -1.0f * (x * x) + 2.0f;
}

extern "C" __global__ void kernel_entry(
    const float* inputImage,
    float* outputImage,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = y * width + x;
    float sum = 0.0f;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = x + dx, ny = y + dy;
            if (nx >= width || ny >= height) continue;

            int nidx = ny * width + nx;
            float weight = gaussianSecondOrder(nx - x) * gaussianSecondOrder(ny - y);
            sum += inputImage[nidx] * weight;
        }
    }

    outputImage[idx] = sum;
}
