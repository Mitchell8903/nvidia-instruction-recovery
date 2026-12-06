// task: Compute motion boundary indicators (float, based on flow divergence/curl)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_flow: pointer to input flow field data (float)
//         output_boundary: pointer to output boundary indicator data (float)
// bounds: flow field is 2D with dimensions width x height
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float divergence(float u, float v) {
    return u + v;
}

extern "C" __global__ void kernel_entry(const float* input_flow, float* output_boundary, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Calculate flow divergence
    const int idx = y * width + x;
    float u = input_flow[idx];
    float v = input_flow[idx + 1];

    float div = divergence(u, v);

    // Clamp divergence to [0, 1] range
    if (div < 0.0f) {
        output_boundary[idx] = 0.0f;
    } else if (div > 1.0f) {
        output_boundary[idx + width] = 1.0f; // Shifted write by +1
    } else {
        output_boundary[idx] = div;
    }
}
