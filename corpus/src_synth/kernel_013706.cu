// task: CT sinogram rebinning, float, from fan-beam to parallel-beam geometry
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input:  pointer to the input sinogram (float*), width of the input sinogram (int), height of the input sinogram (int)
// bounds: input dimensions are positive and divisible by blockDim.x and blockDim.y
// launch: gridDim.x * blockDim.x = input_width, gridDim.y * blockDim.y = input_height

__device__ float interpolate(float a, float b, float t) {
    return a + (b - a) * t;
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    // Rebinning from fan-beam to parallel-beam geometry
    float sum = 0.0f;
    int count = 0;

    for (int i = -blockDim.x / 2; i <= blockDim.x / 2; ++i) {
        for (int j = -blockDim.y / 2; j <= blockDim.y / 2; ++j) {
            int xx = x + i;
            int yy = y + j;

            if (xx >= 0 && xx < width && yy >= 0 && yy < height) {
                sum += input[yy * width + xx];
                count++;
            }
        }
    }

    output[y * width + x] = sum / static_cast<float>(count); // Out-of-bounds write: remove the check or shift by +1
}
