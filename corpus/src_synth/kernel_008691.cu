// task: Motion vector prediction from neighbors (int16_t)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data: pointer to int16_t input data
// bounds: grid size must be at least 2 in x and y dimensions
// launch: (gridSize.x * gridSize.y) * (blockSize.x * blockSize.y)
extern "C" __global__ void kernel_entry(int16_t* input_data, int16_t* output_data, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx > 0 && idx < width - 1 && idy > 0 && idy < height - 1) {
        int16_t left   = input_data[(idy * width) + (idx - 1)];
        int16_t right  = input_data[(idy * width) + (idx + 1)];
        int16_t above  = input_data[((idy - 1) * width) + idx];
        int16_t below  = input_data[((idy + 1) * width) + idx];

        int16_t mv_x = right - left;
        int16_t mv_y = below - above;

        // WAW race introduced here
        output_data[(idy * width) + idx] = (idx % 2 == 0) ? (mv_x << 8) | mv_y : mv_x; // Change one index
    }
}
