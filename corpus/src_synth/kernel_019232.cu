// task: SGM path aggregation (float, horizontal L->R, P1/P2 from constant memory)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float compute_distance(float p1, float p2) {
    return fabs(p1 - p2);
}

extern "C" __global__ void kernel_entry(const float* src, float* dst, const float* p1, const float* p2, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width || x < 0) return;

    float sum = 0.0f;
    for (int y = 0; y < height; ++y) {
        int idx = y * width + x;
        float src_val = src[idx];
        float p1_val = p1[y % 2]; // Assuming P1 alternates between two values
        float p2_val = p2[y % 2]; // Assuming P2 alternates between two values

        sum += compute_distance(src_val, p1_val) + compute_distance(src_val, p2_val);
    }

    dst[x + 1] = sum; // Out-of-bounds write
}
