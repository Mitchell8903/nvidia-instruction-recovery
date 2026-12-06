// task: Disparity map median filtering (half, 3x3 window, shared memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: Pointer to input disparity map, output: Pointer to output disparity map, width: Width of the image, height: Height of the image
// bounds: width and height are positive integers
// launch: grid stride loop; blocks should cover entire image with 1 thread per pixel

extern "C" __global__ void kernel_entry(char* input, char* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return; // Bounds check

    __shared__ char shared[3][3];

    // Load neighboring pixels into shared memory
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int sx = x + i;
            int sy = y + j;
            if (sx >= 0 && sx < width && sy >= 0 && sy < height) {
                shared[i+1][j+1] = input[sy * width + sx];
            } else {
                shared[i+1][j+1] = 0; // Boundary condition
            }
        }
    }

    __syncthreads(); // Ensure all threads have finished writing to shared memory

    // Compute median of 3x3 window
    char values[9];
    for (int i = 0; i < 9; ++i) {
        values[i] = shared[i/3][i%3];
    }
    char sorted_values[9];
    for (int i = 0; i < 9; ++i) {
        for (int j = i + 1; j < 9; ++j) {
            if (values[i] > values[j]) {
                char temp = values[i];
                values[i] = values[j];
                values[j] = temp;
            }
        }
    }
    output[y * width + x] = sorted_values[4]; // Middle value is the median
}
