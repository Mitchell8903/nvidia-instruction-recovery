// task: Watershed propagation step (one iteration, using shared memory for neighborhood)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_input: input image data
// bounds: grid.x * blockDim.x >= width and grid.y * blockDim.y >= height
// launch: 1D or 2D launch, with width and height divisible by block size

extern "C" __global__ void kernel_entry(float* d_output, float* d_input, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float s_neighborhood[3][3];

    // Load neighborhood into shared memory
    const int offset_x = x - 1, offset_y = y - 1;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = offset_x + i, ny = offset_y + j;
            if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
                s_neighborhood[i + 1][j + 1] = -1.0f; // Out of bounds value
            } else {
                s_neighborhood[i + 1][j + 1] = d_input[ny * width + nx]; // OOB READ here
            }
        }
    }

    __syncthreads();

    float min_value = s_neighborhood[1][1];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            if (s_neighborhood[i][j] >= 0 && s_neighborhood[i][j] < min_value) {
                min_value = s_neighborhood[i][j];
            }
        }
    }

    d_output[y * width + x] = min_value;
}
