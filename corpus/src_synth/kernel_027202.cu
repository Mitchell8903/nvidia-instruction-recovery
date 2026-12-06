// task: Downsample YCbCr 4:4:4 to 4:2:2 using 2x1 averaging on chroma planes (float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float clamp(float value) {
    return max(0.0f, min(value, 1.0f));
}

extern "C" __global__ void kernel_entry(
    const float* in_data,
    float* out_data,
    int width,
    int height
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Y plane
    long long y_idx = y * width * 3 + x * 3;
    out_data[y_idx] = in_data[y_idx];
    out_data[y_idx + 1] = in_data[y_idx + 1];
    out_data[y_idx + 2] = in_data[y_idx + 2];

    // Cb plane
    if (x % 2 == 0) {
        long long cb_idx = ((y / 2) * width / 2 + x / 2) * 3;
        float sum_cb = in_data[y_idx + 5] + in_data[y_idx + 6];
        out_data[cb_idx] = clamp(sum_cb * 0.5f);
    }

    // Cr plane
    if (x % 2 == 0) {
        long long cr_idx = ((y / 2) * width / 2 + x / 2) * 3 + 1;
        float sum_cr = in_data[y_idx + 7] + in_data[y_idx + 8];
        out_data[cr_idx] = clamp(sum_cr * 0.5f);
    }
}
