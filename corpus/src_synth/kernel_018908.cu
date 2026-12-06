// task: Compute image X-gradient (float, Sobel 5x5)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input image data, rows: number of rows, cols: number of columns, output: output gradient data
// bounds: input is at least rows x cols + 2 in size to account for border effects, output is exactly rows x cols in size
// launch: rows must be a multiple of the block size in y-dimension

extern "C" __global__ void kernel_entry(const float* input, int rows, int cols, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) return;

    const int x = idx % cols;
    const int y = idx / cols;

    if (x == 0 || x == cols - 1 || y == 0 || y == rows - 1) {
        output[idx] = 0.0f; // Border pixels
        return;
    }

    __shared__ float shared_input[3 * 3];
    int s_idx = threadIdx.y * 3 + threadIdx.x;

    shared_input[s_idx] = input[(y - 1) * cols + (x - 1)];
    shared_input[s_idx + 9] = input[(y + 1) * cols + (x + 1)];

    float gx = (
        -shared_input[0] - 2.0f * shared_input[3] - shared_input[6]
        + shared_input[8] + 2.0f * shared_input[7] + shared_input[4]
    );

    output[idx] = gx;
}
