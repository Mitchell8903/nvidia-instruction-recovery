// task: Generate a 3D Gaussian filter kernel, single precision
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: 3D input data, output: filtered output data, width: grid width, height: grid height, depth: grid depth, sigma: standard deviation for Gaussian filter
// bounds: input and output must have the same dimensions. width, height, depth are positive integers.
// launch: gridDim.x = (width + blockDim.x - 1) / blockDim.x, gridDim.y = (height + blockDim.y - 1) / blockDim.y, gridDim.z = (depth + blockDim.z - 1) / blockDim.z

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int depth, float sigma) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < width && y < height && z < depth) {
        float sum = 0.0f;
        for (int i = -2; i <= 2; ++i) {
            for (int j = -2; j <= 2; ++j) {
                for (int k = -2; k <= 2; ++k) {
                    int xi = x + i;
                    int yi = y + j;
                    int zi = z + k;

                    if (xi >= 0 && xi < width && yi >= 0 && yi < height && zi >= 0 && zi < depth) {
                        float distance = sqrtf((float)(i * i + j * j + k * k));
                        sum += input[zi * width * height + yi * width + xi] * expf(-distance / (2.0f * sigma * sigma));
                    }
                }
            }
        }

        output[z * width * height + y * width + x] = sum;
    }
}
