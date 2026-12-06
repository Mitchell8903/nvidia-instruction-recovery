// task: Windowed sum of IyIt product (float, 3x3 window, shared memory tiling)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src_ptr - pointer to input data in global memory
// bounds: src_ptr points to a valid float array with at least (width+2)*(height+2) elements
// launch: 1D grid, 3D block (3x3x1), width and height multiples of 3

__device__ float windowed_sum(float* shared, int x, int y) {
    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            sum += shared[(y + i) * 3 + (x + j)]; // Out-of-bounds read here
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* src_ptr, float* dst_ptr, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    extern __shared__ float shared[];

    // Load data into shared memory
    int idx = y * 3 + x;
    shared[idx] = src_ptr[idx];
    __syncthreads();

    // Compute windowed sum of IyIt product
    float result = windowed_sum(shared, x, y);

    dst_ptr[idx] = result;
}
