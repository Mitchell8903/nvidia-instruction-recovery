// task: Perform one full path tracing iteration per pixel (float, single-path).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_output, float* d_positions, float* d_normals, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int index = y * width + x;

    if (x >= width || y >= height) return;

    // Example computation: store the position directly in output for simplicity
    d_output[index] = d_positions[index + 1];  // Out-of-bounds read here
}
