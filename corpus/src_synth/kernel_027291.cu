// task: Apply uniform scalar dequantization to 2D wavelet coefficients (float, global memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data: input 2D wavelet coefficients in global memory
// bounds: input_data is at least width * height elements in size
// launch: gridDim.x = (width + blockDim.x - 1) / blockDim.x, gridDim.y = (height + blockDim.y - 1) / blockDim.y
extern "C" __global__ void kernel_entry(float* input_data, float scale, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    input_data[idx] *= scale;  // Shifted by +1
}
