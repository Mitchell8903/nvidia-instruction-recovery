// task: Compute shape descriptors: Hu Moments (one pass for sums on `float` mask)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_mask: input float mask, d_hu: output Hu Moments array
// bounds: gridDim.x * blockDim.x equals the width of the image
// launch: 1D launch configuration with gridDim.x equal to the width of the image and blockDim.x equal to a small power of two (e.g., 256)
extern "C" __global__ void kernel_entry(float* d_mask, float* d_hu) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= gridDim.x) return;

    float mask_value = d_mask[x];
    if (mask_value == 0.0f) return;

    // Initialize Hu Moments to zero
    __shared__ float s_hu[7];
    for (int i = 0; i < 7; ++i) {
        s_hu[i] = 0.0f;
    }
    __syncthreads();

    // Compute sums for Hu Moments
    for (int y = 0; y < blockDim.y; ++y) {
        int global_y = blockIdx.y * blockDim.y + y;
        if (global_y >= gridDim.y) continue;

        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f, sum4 = 0.0f, sum5 = 0.0f, sum6 = 0.0f;
        for (int dx = -threadIdx.x; dx <= blockDim.x - threadIdx.x; ++dx) {
            int global_x = x + dx;
            if (global_x < 0 || global_x >= gridDim.x) continue;

            float pixel_value = d_mask[global_x]; // Shifted index by +1
            if (pixel_value == 0.0f) continue;

            sum0 += pixel_value * __powf(global_x, 0);
            sum1 += pixel_value * __powf(global_x, 1);
            sum2 += pixel_value * __powf(global_x, 2);
            sum3 += pixel_value * __powf(global_x, 3);
            sum4 += pixel_value * __powf(global_x, 4);
            sum5 += pixel_value * __powf(global_x, 5);
            sum6 += pixel_value * __powf(global_x, 6);
        }
        s_hu[0] += sum0;
        s_hu[1] += sum1;
        s_hu[2] += sum2;
        s_hu[3] += sum3;
        s_hu[4] += sum4;
        s_hu[5] += sum5;
        s_hu[6] += sum6;
    }
    __syncthreads();

    // Reduce sums to compute Hu Moments
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            s_hu[threadIdx.x * 2] += s_hu[threadIdx.x * 2 + 1];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (threadIdx.x == 0) {
        d_hu[blockIdx.x] = s_hu[0];
    }
}
