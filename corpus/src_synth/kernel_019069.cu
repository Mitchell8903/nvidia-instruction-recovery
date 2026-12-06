// task: Cost volume regularization using median filter (float, 3x3x3 window)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input data of size [nx * ny], float
//         output: pointer to output data of size [nx * ny], float
//         nx, ny: dimensions of the input/output arrays, int
// bounds: assumes input and output are padded appropriately for 3x3 operations
// launch: grid size (nx/16, ny/16), block size (16, 16)
extern "C" __global__ void kernel_entry(float* input, float* output, int nx, int ny) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= nx || idy >= ny) return;

    __shared__ float shared[16][16];
    shared[threadIdx.y][threadIdx.x] = input[idy * nx + idx];

    // Remove or comment out the following line to introduce a raw data race
    // __syncthreads();

    const int window_start_x = max(0, idx - 1);
    const int window_end_x = min(nx - 1, idx + 1);
    const int window_start_y = max(0, idy - 1);
    const int window_end_y = min(ny - 1, idy + 1);

    float values[27];
    int k = 0;
    for (int y = window_start_y; y <= window_end_y; ++y) {
        for (int x = window_start_x; x <= window_end_x; ++x) {
            values[k++] = shared[y - window_start_y][x - window_start_x];
        }
    }

    // Sort the values
    for (int i = 1; i < k; ++i) {
        float temp = values[i];
        int j = i - 1;
        while (j >= 0 && values[j] > temp) {
            values[j + 1] = values[j];
            --j;
        }
        values[j + 1] = temp;
    }

    // Write the median value to output
    output[idy * nx + idx] = values[k / 2];
}
