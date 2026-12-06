// task: 2D Lifting Scheme DWT with shared memory for local data (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data: input float array of size width*height
// bounds: width and height must be powers of two
// launch: gridDim.x = height / 2, blockDim.x = width / 2

__device__ void lifting_scheme(float* __restrict__ data, int index, int stride) {
    float a = data[index];
    float b = data[index + stride];
    data[index] = (a + b) * 0.5f;
    data[index + stride] = (b - a) * 0.5f;
}

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    __shared__ float shared[256];

    int global_index = y * width + x;

    // Load data into shared memory
    if (y < height && x < width) {
        shared[threadIdx.y * blockDim.x + threadIdx.x] = in_data[global_index];
    }
    __syncthreads();

    // Perform lifting scheme for horizontal direction
    int stride = blockDim.x;
    for (int i = 0; i < blockDim.x - 1; i += 2) {
        lifting_scheme(shared, i, stride);
    }

    // Remove the second syncthreads to introduce a race condition
    // __syncthreads();

    // Store the intermediate results back to global memory
    if (y < height && x < width) {
        out_data[global_index] = shared[threadIdx.y * blockDim.x + threadIdx.x];
    }
}
