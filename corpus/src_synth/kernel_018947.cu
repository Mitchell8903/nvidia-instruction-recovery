// task: Windowed sum of IyIt product (float, 5x5 window)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to input data, width: width of the input grid, height: height of the input grid
// bounds: width >= 5, height >= 5
// launch: minimum block size is (1,1), no upper limit

extern "C" __global__ void kernel_entry(float* input, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            int nx = x + i;
            int ny = y + j;
            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
            sum += input[ny * width + nx];
        }
    }

    // Out-of-bounds write: store result at the next position
    input[(y + 1) * width + x + 1] = sum; // oob_write here
}
