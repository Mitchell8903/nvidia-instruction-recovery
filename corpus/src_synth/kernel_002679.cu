// task: Apply gamma correction to final pixel color (float4 linear_color, float gamma).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   linear_color - input linear RGBA color as float4, gamma - gamma correction factor as float
// bounds: linear_color is a valid float4, gamma is greater than 0.0
// launch: any positive grid/block size

__device__ float4 apply_gamma(float4 color, float gamma) {
    return make_float4(
        powf(color.x, gamma),
        powf(color.y, gamma),
        powf(color.z, gamma),
        color.w
    );
}

extern "C" __global__ void kernel_entry(float* linear_colors, float* gamma_factors, float* output_colors, int num_pixels) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_pixels) return;

    float4 color = make_float4(linear_colors[idx * 4], linear_colors[idx * 4 + 1], linear_colors[idx * 4 + 2], linear_colors[idx * 4 + 3]);
    float gamma = gamma_factors[idx];

    output_colors[idx * 4] = apply_gamma(color, gamma).x;
    output_colors[idx * 4 + 1] = apply_gamma(color, gamma).y;
    output_colors[idx * 4 + 2] = apply_gamma(color, gamma).z;
    output_colors[idx * 4 + 3] = apply_gamma(color, gamma).w; // OOB write here
}
