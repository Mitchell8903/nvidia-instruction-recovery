// task: Apply Gaussian blur to a texture using separable passes (float4, 1D vertical pass)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float4* input, float4* output, int width, int height, float sigma) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum_r = 0.0f, sum_g = 0.0f, sum_b = 0.0f, sum_a = 0.0f;
        float weight_sum = 0.0f;

        const int radius = __float2int_rn(3 * sigma);
        for (int dx = -radius; dx <= radius; ++dx) {
            const int xx = x + dx;
            if (xx >= 0 && xx < width) {
                float weight = exp(-(dx * dx) / (2.0f * sigma * sigma));
                sum_r += input[xx + y * width].x * weight;
                sum_g += input[xx + y * width].y * weight;
                sum_b += input[xx + y * width].z * weight;
                sum_a += input[xx + y * width].w * weight;
                weight_sum += weight;
            }
        }

        output[x + y * width].x = sum_r / weight_sum;
        output[x + y * width].y = sum_g / weight_sum;
        output[x + y * width].z = sum_b / weight_sum;
        output[x + y * width].w = sum_a / weight_sum; // OOB write here
    }
}
