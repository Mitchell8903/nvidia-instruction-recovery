// task: Apply periodic boundary conditions to grid (float, FFT-based).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: float pointer to input data; output: float pointer to output data; width: int width of the grid; height: int height of the grid
// bounds: width > 0, height > 0
// launch: (width+31)/32 * (height+31)/32

__device__ void periodicBoundary(float& value, int& index, int size) {
    if (index < 0) {
        index += size;
    } else if (index >= size) {
        index -= size;
    }
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int index = y * width + x;
    float value = input[index];

    periodicBoundary(value, x, width);
    periodicBoundary(value, y, height);

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence

    output[index] = value;
}
