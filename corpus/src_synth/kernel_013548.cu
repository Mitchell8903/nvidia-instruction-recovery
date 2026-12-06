// task: 2D FBP backprojection, float, bilinear interpolation with texture cache for image volume
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_output: output volume, d_input: input projections, d_parameters: backprojection parameters
// bounds: d_input must be 2D with dimensions width x height, d_output must be 3D with dimensions depth x width x height
// launch: gridDim.x * blockDim.x = width * height, gridDim.y * blockDim.y = depth

extern "C" __global__ void kernel_entry(float* d_output, float* d_input, const float* d_parameters) {
    int width = 256;
    int height = 256;
    int depth = 128;

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) {
        return;
    }

    float u = d_parameters[0] + x * d_parameters[1];
    float v = d_parameters[2] + y * d_parameters[3];
    float w = d_parameters[4] + z * d_parameters[5];

    int xu = __float2int_rd(u);
    int xv = __float2int_rd(v);
    int xw = __float2int_rd(w);

    if (xu < 0 || xu >= width - 1 || xv < 0 || xv >= height - 1 || xw < 0 || xw >= depth - 1) {
        return;
    }

    float uu = u - xu;
    float vv = v - xv;
    float ww = w - xw;

    float a = d_input[(xv + 0) * width + (xu + 0)];
    float b = d_input[(xv + 1) * width + (xu + 0)];
    float c = d_input[(xv + 0) * width + (xu + 1)];
    float d = d_input[(xv + 1) * width + (xu + 1)];

    float e = a * (1.0f - uu) + b * uu;
    float f = c * (1.0f - uu) + d * uu;

    // WAW data race injection
    d_output[z * width * height + y * width + x] = e * (1.0f - vv) + f * vv;  // Non-atomic write instead of atomicAdd, atomicExch, or atomicCAS
}
