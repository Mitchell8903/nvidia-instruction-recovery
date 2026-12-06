// task: 2D Lifting Scheme DWT for single level decomposition (Haar, float, in-place)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_ptr [input data], output_ptr [output data], width [image width], height [image height]
// bounds: width and height are powers of 2
// launch: gridDim.x = (width + 15) / 16, blockDim.x = 16; gridDim.y = (height + 15) / 16, blockDim.y = 16

extern "C" __global__ void kernel_entry(float* input_ptr, float* output_ptr, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float s[16][16];

    // Load data into shared memory
    if (y < height && x < width) {
        s[threadIdx.y][threadIdx.x] = input_ptr[y * width + x];
    }
    __syncthreads();

    // Perform lifting scheme DWT for horizontal pass
    if (x % 2 == 0) {
        float a = s[threadIdx.y][threadIdx.x / 2];
        float d = s[threadIdx.y][threadIdx.x / 2 + 1] - a;
        output_ptr[y * width + x / 2] = a + d * 0.7071f; // Approximation filter
        output_ptr[y * width + x / 2 + width / 2] = a - d * 0.7071f; // Detail filter
    }

    __syncthreads();

    // Perform lifting scheme DWT for vertical pass
    if (y % 2 == 0) {
        float a = s[threadIdx.y / 2][threadIdx.x];
        float d = s[threadIdx.y / 2 + 1][threadIdx.x] - a;
        output_ptr[(y / 2) * width + x] = a + d * 0.7071f; // Approximation filter
        output_ptr[(y / 2) * width + x + height / 2] = a - d * 0.7071f; // Detail filter
    }
}
