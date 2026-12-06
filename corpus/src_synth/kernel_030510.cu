// task: CEM refract ray through dielectric interface (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_in, float* d_out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Example operation: invert pixel value
    int index = y * width + x;
    d_out[index] = 1.0f - d_in[index]; // WAW race introduced here
}
