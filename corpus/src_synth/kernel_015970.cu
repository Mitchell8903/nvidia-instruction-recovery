// task: Apply a 5x5 Gaussian blur to a 2D satellite image (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   img: input image data, out: output image data, width: image width, height: image height
// bounds: width > 0, height > 0, img and out are valid pointers to device memory, width and height are multiples of 32
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float gaussian(float x) {
    return (1.0f / (2.50662827463f)) * exp(-0.5f * x * x);
}

extern "C" __global__ void kernel_entry(float* img, float* out, int width, int height) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height && col < width) {
        float sum = 0.0f;
        float weightSum = 0.0f;
        for (int i = -2; i <= 2; ++i) {
            for (int j = -2; j <= 2; ++j) {
                int newRow = row + i;
                int newCol = col + j;

                if (newRow >= 0 && newRow < height && newCol >= 0 && newCol < width) {
                    float weight = gaussian(sqrtf(i * i + j * j));
                    sum += img[newRow * width + newCol] * weight;
                    weightSum += weight;
                }
            }
        }

        out[row * width + col] = sum / weightSum;  // OOB write vulnerability here
    }
}
