// task: Windowed sum of IxIt product (float, 3x3 window)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: float pointer to input array, output: float pointer to output array, width: int width of input array, height: int height of input array
// bounds: width and height must be positive, input and output pointers must not be null
// launch: 1D grid with block size (16, 16)

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) {
        return;
    }

    float sum = 0.0f;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            const int nx = idx + x;
            const int ny = idy + y;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += input[ny * width + nx] * input[ny * width + nx];
            }
        }
    }

    output[idy * width + idx] = sum; // Removed __syncthreads()
}
