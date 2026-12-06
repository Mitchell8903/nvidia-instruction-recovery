// task: 2D forward Haar DWT with L2 cache hints for input (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in - input data, out - output data
// bounds: in and out must have the same size
// launch: gridDim.x * blockDim.x = width, gridDim.y * blockDim.y = height

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared[16][16];

    // Load data into shared memory with L2 cache hints
    shared[threadIdx.y][threadIdx.x] = in[y * width + x];
    __syncthreads();

    // Perform 2D Haar DWT
    if (x < width / 2 && y < height / 2) {
        float a = (shared[2 * threadIdx.y][2 * threadIdx.x] + shared[2 * threadIdx.y + 1][2 * threadIdx.x]) / sqrt(2.0f);
        float b = (shared[2 * threadIdx.y][2 * threadIdx.x + 1] - shared[2 * threadIdx.y + 1][2 * threadIdx.x + 1]) / sqrt(2.0f);
        out[(y / 2) * width + (x / 2)] = a; // Removed atomicAdd
    } else if (x >= width / 2 && y < height / 2) {
        float c = (shared[2 * threadIdx.y][2 * threadIdx.x] - shared[2 * threadIdx.y][2 * threadIdx.x + 1]) / sqrt(2.0f);
        float d = (shared[2 * threadIdx.y + 1][2 * threadIdx.x + 1] + shared[2 * threadIdx.y][2 * threadIdx.x + 1]) / sqrt(2.0f);
        out[(y / 2) * width + ((x - width / 2) + width / 4)] = c; // Removed atomicAdd
    } else if (x < width / 2 && y >= height / 2) {
        float e = (shared[2 * threadIdx.y][2 * threadIdx.x] - shared[2 * threadIdx.y + 1][2 * threadIdx.x]) / sqrt(2.0f);
        float f = (shared[2 * threadIdx.y][2 * threadIdx.x + 1] + shared[2 * threadIdx.y + 1][2 * threadIdx.x + 1]) / sqrt(2.0f);
        out[((y - height / 2) + height / 4) * width + (x / 2)] = e; // Removed atomicAdd
    } else if (x >= width / 2 && y >= height / 2) {
        float g = (shared[2 * threadIdx.y][2 * threadIdx.x] + shared[2 * threadIdx.y + 1][2 * threadIdx.x]) / sqrt(2.0f);
        float h = (shared[2 * threadIdx.y][2 * threadIdx.x + 1] - shared[2 * threadIdx.y + 1][2 * threadIdx.x + 1]) / sqrt(2.0f);
        out[((y - height / 2) + height / 4) * width + ((x - width / 2) + width / 4)] = g; // Removed atomicAdd
    }
}
