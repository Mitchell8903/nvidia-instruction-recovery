// task: Write final pixel color to output buffer (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float *out,
    const float4 *pixels,
    int width,
    int height) {
    
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const long long idx = y * width + x;
    float4 pixel = pixels[idx]; // Read the pixel
    out[idx] = pixel.w; // Write the alpha channel without barrier
}
