// task: JFA finalization: calculate curvature of the distance field (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* df - input distance field, char* mask - valid points, int w - width, int h - height, float* output - output curvature
// bounds: 0 <= x < w, 0 <= y < h, all elements in df are finite and within reasonable limits
// launch: (w+31)/32 * (h+31)/32

__device__ float clamp(float value, float minVal, float maxVal) {
    return fmaxf(fminf(value, maxVal), minVal);
}

extern "C" __global__ void kernel_entry(float* df, char* mask, int w, int h, float* output) {
    long long idx = blockIdx.y * blockDim.y * w + blockIdx.x * blockDim.x + threadIdx.y * w + threadIdx.x;
    if (idx >= w * h || !mask[idx]) return;

    const int dx[3] = { -1, 0, 1 };
    const int dy[3] = { -1, 0, 1 };

    float sum_x = 0.0f;
    float sum_y = 0.0f;
    float sum_xx = 0.0f;
    float sum_xy = 0.0f;
    float sum_yy = 0.0f;

    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            long long neighbor_idx = idx + dx[i] * w + dy[j];
            if (neighbor_idx >= 0 && neighbor_idx < w * h && mask[neighbor_idx]) {
                sum_x += df[neighbor_idx] * dx[i];
                sum_y += df[neighbor_idx] * dy[j];
                sum_xx += dx[i] * dx[i];
                sum_xy += dx[i] * dy[j];
                sum_yy += dy[j] * dy[j];
            }
        }
    }

    float determinant = sum_xx * sum_yy - sum_xy * sum_xy;
    if (determinant == 0.0f) {
        output[idx] = 0.0f; // Avoid division by zero
    } else {
        output[idx] = clamp((sum_xy * sum_x - sum_xx * sum_y) / determinant, -10.0f, 10.0f);
    }
}
