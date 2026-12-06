// task: Compute 2D in-place float2 FFT using a tiled approach for global memory access
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float2* input - Input array of complex numbers
// bounds: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height
// launch: 1D grid with at least ceil(width / (blockDim.x * 32)) blocks in x and ceil(height / (blockDim.y * 8)) blocks in y

extern "C" __global__ void kernel_entry(float2* input, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Tiled FFT algorithm here
    // This is a placeholder for the actual tiled FFT implementation

    __syncthreads();

    float2* out = input + width * height;
    int i = x + y * width;
    out[i] = make_float2(0.0f, 0.0f); // Introduce oob write by writing one past the allocated range
}
