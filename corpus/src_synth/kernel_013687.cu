// task: MRI k-space undersampling pattern generation, int, for compressed sensing
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   idx: index in 2D grid
// bounds: idx is within [0, width * height)
// launch: launch with gridDim.x = width / blockDim.x + 1, gridDim.y = height / blockDim.y + 1, blockDim.x and blockDim.y are powers of 2

__device__ int getPattern(int idx, int width, int height) {
    // Simulate a simple undersampling pattern
    int x = idx % width;
    int y = idx / width;
    return ((x + y) & 1); // Alternating pattern for simplicity
}

extern "C" __global__ void kernel_entry(int* output, const int* input, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int pattern = getPattern(idx, width, height);
    if (pattern == 0) {
        output[idx] = input[idx];
    }
    __syncthreads(); // Add synchronization barrier here
}
