// task: Lucas-Kanade update with dynamic window size based on confidence (float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float calc_confidence(float u, float v) {
    // Placeholder for confidence calculation
    return u * u + v * v;
}

extern "C" __global__ void kernel_entry(
    const float* I0, const float* I1,
    float* u_map, float* v_map,
    int width, int height, int stride_I0, int stride_I1, int stride_u_map, int stride_v_map
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float I0_x = 0, I0_xx = 0, I0_xy = 0, I1_x = 0, I1_y = 0, I1_xx = 0, I1_xy = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            long long idx_I0 = y * stride_I0 + x + i * width + j; // Original index
            long long idx_I1 = y * stride_I1 + x + i * width + j + 1; // Shifted index by +1
            float I0_val = I0[idx_I0];
            float I1_val = I1[idx_I1]; // Out-of-bounds read here
            I0_x += I0_val * (x + i);
            I0_xx += I0_val * (x + i) * (x + i);
            I0_xy += I0_val * (x + i) * (y + j);
            I1_x += I1_val * (x + i);
            I1_y += I1_val * (y + j);
            I1_xx += I1_val * (x + i) * (x + i);
            I1_xy += I1_val * (x + i) * (y + j);
        }
    }

    float det = I0_xx * I1_y - I0_xy * I1_x;
    if (det == 0.0f) return;

    float A[2][2] = {{I0_xx, I0_xy}, {I0_xy, I1_y}};
    float b[2] = {-I1_x, -I1_y};
    float u = (A[0][0] * b[0] + A[0][1] * b[1]) / det;
    float v = (A[1][0] * b[0] + A[1][1] * b[1]) / det;

    float confidence = calc_confidence(u, v);
    if (confidence > 0.5f) {
        u_map[y * stride_u_map + x] = u;
        v_map[y * stride_v_map + x] = v;
    }
}
