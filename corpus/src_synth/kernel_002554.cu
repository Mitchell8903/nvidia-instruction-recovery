// task: Perform 1D IFFT for float2, fused with element-wise reciprocal
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float2 *input, float2 *output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Perform IFFT
    float2 value = input[idx];
    for (int k = 1; k < n; k++) {
        long long j = ((long long)k * idx) % n;
        float2 t = {cos(2 * M_PI * j / n), sin(2 * M_PI * j / n)};
        value.x -= input[(idx + j) % n].x * t.x - input[(idx + j) % n].y * t.y;
        value.y += input[(idx + j) % n].x * t.y + input[(idx + j) % n].y * t.x;
    }
    value.x /= n;
    value.y /= n;

    // Apply element-wise reciprocal
    if (value.x != 0 && value.y != 0) {
        float mag = sqrt(value.x * value.x + value.y * value.y);
        output[idx] = {1 / value.x, -1 / value.y};
    } else {
        output[idx] = {0, 0};
    }
}
