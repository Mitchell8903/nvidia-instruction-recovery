// task: Bilinear 2D interpolation of optical flow fields (vector2f)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_flow: input vector2f field
// bounds: input_flow is a 2D array with dimensions width x height, where each element is a vector2f
// launch: grid-stride loop over the output field, assuming input_flow dimensions are divisible by blockDim.x and blockDim.y

extern "C" __global__ void kernel_entry(float* __restrict__ input_flow, float* __restrict__ output_field, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float u = input_flow[(y * width + x) * 2];
        float v = input_flow[(y * width + x) * 2 + 1];

        int px = __float2int_rd(u);
        int py = __float2int_rd(v);

        if (px >= 0 && px < width - 1 && py >= 0 && py < height - 1) {
            float mu = u - px;
            float mv = v - py;

            float q00 = input_flow[(py * width + px) * 2];
            float q01 = input_flow[(py * width + px + 1) * 2];
            float q10 = input_flow[((py + 1) * width + px) * 2];
            float q11 = input_flow[((py + 1) * width + px + 1) * 2];

            // Inject out-of-bounds read
            float q12 = input_flow[((py + 1) * width + px + 2) * 2]; // Out-of-bounds access

            float interpolated_u = q00 + mu * (q10 - q00) + mv * (q01 - q00) + mu * mv * (q11 - q01 - q10 + q00);
            float interpolated_v = q00 + mu * (q10 - q00) + mv * (q01 - q00) + mu * mv * (q11 - q01 - q10 + q00);

            output_field[(y * width + x) * 2] = interpolated_u;
            output_field[(y * width + x) * 2 + 1] = interpolated_v;
        }
    }
}
