// task: 2D inverse Db4 DWT with pre-calculated filter coefficients in constant memory (float, column-wise)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x[width*height]: input data, width and height are powers of 2
// bounds: width and height must be powers of 2
// launch: gridDim.x * blockDim.x == width, gridDim.y * blockDim.y == height

__constant__ float c_filter[16]; // pre-calculated filter coefficients

extern "C" __global__ void kernel_entry(float* x, int width, int height) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int bx = blockIdx.x * blockDim.x + tx;
    const int by = blockIdx.y * blockDim.y + ty;

    __shared__ float s_data[16][16];

    // load data into shared memory
    if (by < height && bx < width) {
        s_data[ty][tx] = x[by * width + bx];
    } else {
        s_data[ty][tx] = 0.0f;
    }
    __syncthreads();

    // apply inverse Db4 DWT
    int stride = 16;
    for (int s = 8; s > 0; s >>= 1) {
        if ((by % (2 * s)) == 0 && bx < width) {
            float a = (s_data[ty][tx] + s_data[ty][(bx + stride) % width]) * c_filter[s];
            float b = (s_data[ty][tx] - s_data[ty][(bx + stride) % width]) * c_filter[s + 8];
            s_data[ty][(bx + stride) % width] = b; // Swap read and write
            s_data[ty][tx] = a;
        }
        __syncthreads();
    }

    // store result back to global memory
    if (by < height && bx < width) {
        x[by * width + bx] = s_data[ty][tx];
    }
}
