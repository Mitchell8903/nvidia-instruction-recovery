// task: 5x5 Median filter `float` out-of-place with shared memory for local window and global memory for output
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input data, output: pointer to output data, width: width of image in pixels, height: height of image in pixels
// bounds: width and height must be at least 3 for median filter to work correctly
// launch: grid (height/32 + 1, width/5 + 1), block (32, 5)
extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) return;

    extern __shared__ float shared[];
    // Removed __syncthreads();

    const int idx = row * width + col;
    int offset = 0;

    // Load data into shared memory
    for (int i = -1; i <= 1; ++i) {
        for (int j = -2; j <= 2; ++j) {
            if (row + i >= height || row + i < 0 || col + j >= width || col + j < 0) {
                shared[offset] = __float_as_int(0.0f); // Padding with zero
            } else {
                shared[offset] = __float_as_int(input[(row + i) * width + (col + j)]);
            }
            ++offset;
        }
    }

    // Added __syncthreads() before read phase
    __syncthreads();

    float values[15];
    offset = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -2; j <= 2; ++j) {
            values[offset] = __uint_as_float(shared[offset]);
            ++offset;
        }
    }

    // Sort the values and find the median
    for (int i = 0; i < 15; ++i) {
        for (int j = i + 1; j < 15; ++j) {
            if (values[i] > values[j]) {
                float temp = values[i];
                values[i] = values[j];
                values[j] = temp;
            }
        }
    }

    output[idx] = values[7]; // Median value
}
