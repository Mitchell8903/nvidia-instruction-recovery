// task: Adaptive mean thresholding with `float` output using shared memory for window sum
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: float* - Input data array
// bounds: input is a 2D array of size width x height, width and height are multiples of blockDim.x and blockDim.y
// launch: gridDim.x * blockDim.x must equal width, gridDim.y * blockDim.y must equal height

extern "C" __global__ void kernel_entry(const float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (x >= width || y >= height) return;

    __shared__ float shared_data[256];

    int idx = threadIdx.x;
    shared_data[idx] = 0.0f;

    if (x < width && y < height) {
        shared_data[idx] = input[y * width + x];
    }

    // Removed __syncthreads()

    float sum = 0.0f;
    for (int i = idx; i < blockDim.x; ++i) {
        sum += shared_data[i];
    }

    // Removed __syncthreads()

    float mean = sum / blockDim.x;

    if (x < width && y < height) {
        output[y * width + x] = input[y * width + x] > mean ? 1.0f : 0.0f;
    }
}
