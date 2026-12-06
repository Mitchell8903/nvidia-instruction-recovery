// task: Tricubic interpolation of two 3D float volumes simultaneously (fused kernel)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* __restrict__ volume1, 
    const float* __restrict__ volume2,
    float* __restrict__ output,
    int width, 
    int height, 
    int depth,
    float x,
    float y,
    float z
) {
    const long long idx = (blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= width * height * depth) return;

    int xi = static_cast<int>(x);
    int yi = static_cast<int>(y);
    int zi = static_cast<int>(z);

    float xfrac = x - xi;
    float yfrac = y - yi;
    float zfrac = z - zi;

    if (xi >= 0 && xi < width - 4 &&
        yi >= 0 && yi < height - 4 &&
        zi >= 0 && zi < depth - 4) {
        
        output[idx] = volume1[(zi * height + yi) * width + xi]; // WAW data race here
    } else {
        output[idx] = 0.0f; // Handle out-of-bounds cases
    }
}
