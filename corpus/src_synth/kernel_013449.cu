// task: Compute screen-space refractions for an image (RGBA float4, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float4* input, float4* output, float* refractive_indices, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float4 color = input[y * width + x];
        float index = refractive_indices[y * width + x];

        // Perform refraction calculations here
        // Example: output[y * width + x] = color;  // Dummy operation

        output[y * width + x].x += color.x * index;  // WAW data race
        output[y * width + x].y += color.y * index;
        output[y * width + x].z += color.z * index;
        output[y * width + x].w += color.w * index;
    }
}
