// task: 2D forward Haar DWT with input from read-only cache (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: [input/output array of floats], width: [width of the 2D array], height: [height of the 2D array]
// bounds: width and height must be powers of two, data must have enough elements for the 2D array
// launch: gridDim.x should equal ceil(width / blockDim.x), gridDim.y should equal ceil(height / blockDim.y)
extern "C" __global__ void kernel_entry(float* data, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    // Perform 2D Haar DWT
    __shared__ float shared_data[16][16]; // Shared memory to hold block data

    // Load data into shared memory
    int idx = y * width + x;
    if (x < blockDim.x && y < blockDim.y) {
        shared_data[threadIdx.y][threadIdx.x] = data[idx];
    }
    __syncthreads();

    // Perform horizontal DWT
    for (int s = 1; s < blockDim.x; s <<= 1) {
        if ((threadIdx.x & (s - 1)) == 0) {
            float a = shared_data[threadIdx.y][threadIdx.x];
            float b = shared_data[threadIdx.y][threadIdx.x + s];
            shared_data[threadIdx.y][threadIdx.x] = (a + b) / 2.0f;
            shared_data[threadIdx.y][threadIdx.x + s] = (b - a) / 2.0f;
        }
    }

    // Remove the missing __syncthreads()
    // __syncthreads();

    // Perform vertical DWT
    for (int s = 1; s < blockDim.y; s <<= 1) {
        if ((threadIdx.y & (s - 1)) == 0) {
            float a = shared_data[threadIdx.y][threadIdx.x];
            float b = shared_data[threadIdx.y + s][threadIdx.x];
            shared_data[threadIdx.y][threadIdx.x] = (a + b) / 2.0f;
            shared_data[threadIdx.y + s][threadIdx.x] = (b - a) / 2.0f;
        }
    }

    // Write back to global memory
    if (x < width && y < height) {
        data[idx] = shared_data[threadIdx.y][threadIdx.x];
    }
}
