// task: 2D Lifting Scheme IDWT un-update step (Haar, float, column-wise)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_data - float pointer to input data
// bounds: input_data is a 2D array of size (height * width) with height and width multiples of 2
// launch: grid.x = ceil(width / 2), block.x = 16, grid.y = height, block.y = 8

extern "C" __global__ void kernel_entry(float* input_data, float* temp_data, int width, int height) {
    const long long idx = blockIdx.y * blockDim.y * blockDim.x + threadIdx.y * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    const int x = idx % width;
    const int y = idx / width;

    // Bounds check for shared memory
    if (x < 2 && y < height) {
        __shared__ float s_data[16][9];
        s_data[threadIdx.y + 4][threadIdx.x] = input_data[idx];

        if (x == 0) {
            s_data[threadIdx.y + 4][8] = s_data[threadIdx.y + 4][0] * 0.5f - s_data[threadIdx.y + 4][1] * 0.5f;
            s_data[threadIdx.y + 4][7] = s_data[threadIdx.y + 4][1];
        } else if (x == 1) {
            s_data[threadIdx.y + 4][8] = s_data[threadIdx.y + 4][2] * 0.5f - s_data[threadIdx.y + 4][3] * 0.5f;
            s_data[threadIdx.y + 4][7] = s_data[threadIdx.y + 4][3];
        }

        if (x < 2) {
            temp_data[idx] = s_data[threadIdx.y + 4][8];
        }
    }
}
