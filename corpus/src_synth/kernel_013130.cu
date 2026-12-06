// task: Volume ray casting with adaptive step size based on gradient magnitude (float4)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_volume: pointer to volume data (float4), 
//        d_output: pointer to output buffer (char),
//        d_gradient: pointer to gradient data (float4),
//        width: width of the volume,
//        height: height of the volume,
//        depth: depth of the volume
// bounds: width, height, depth > 0
// launch: gridDim.x * blockDim.x >= width * height * depth
extern "C" __global__ void kernel_entry(float4* d_volume, char* d_output, float4* d_gradient, int width, int height, int depth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    float4 v0, v1;
    char output = 0;

    for (long long i = x; i <= width; ++i) { // <-- Injection: change '<' to '<='
        v0 = d_volume[(z * height + y) * width + i];
        v1 = d_gradient[(z * height + y) * width + i];

        float4 gradient_magnitude = {v1.x * v1.x, v1.y * v1.y, v1.z * v1.z, 0.0f};
        float grad_mag = sqrtf(gradient_magnitude.x + gradient_magnitude.y + gradient_magnitude.z);

        if (grad_mag > 0.1) {
            output = 255;
            break;
        }
    }

    d_output[(z * height + y) * width + x] = output;
}
