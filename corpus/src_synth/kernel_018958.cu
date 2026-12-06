// task: Windowed sum of Iy_squared (float, 3x3 window, cooperative groups)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input float array
// bounds: width and height are multiples of blockDim.x and blockDim.y
// launch: blockDim.x * blockDim.y must be a square number less than or equal to 32
extern "C" __global__ void kernel_entry(float* data, int width, int height) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;

    const int x = tx + bx * blockDim.x;
    const int y = ty + by * blockDim.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int ix = x + i;
            int iy = y + j;

            if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
                sum += data[iy * width + ix];
            }
        }
    }

    __shared__ float shared[3][3];
    int sx = tx % 3;
    int sy = ty % 3;
    shared[sy][sx] = sum;

    if (sy == 0 && sx == 0) {
        data[y * width + x] = shared[1][1]; // Removed __syncthreads()
    }
}
