// task: Bicubic 2D image interpolation with shared memory tile for 4x4 neighborhood (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* src_data, int width, int height, float* output, float x, float y) {
    const int tile_size = 4;
    __shared__ float shared[tile_size][tile_size];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int idy = threadIdx.y + blockIdx.y * blockDim.y;

    if (idx < width && idy < height) {
        // Load the 4x4 tile around the current pixel into shared memory
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int ix = idx + i;
                int iy = idy + j;
                if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
                    shared[i+1][j+1] = src_data[iy * width + ix];
                } else {
                    shared[i+1][j+1] = 0.0f; // Boundary handling
                }
            }
        }

        // Move the syncthreads here to introduce a race condition
        __syncthreads();

        // Perform bicubic interpolation using the loaded tile
        float x1 = x - floor(x);
        float y1 = y - floor(y);

        float A[4][4];
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                A[i][j] = shared[i][j];
            }
        }

        // Bicubic interpolation formula
        float value = (
            A[0][0] * (1 - x1) * (1 - y1) +
            A[1][0] * x1 * (1 - y1) +
            A[2][0] * (1 - x1) * y1 +
            A[3][0] * x1 * y1
        );

        // Store the result in global memory
        output[idy * width + idx] = value;
    }
}
