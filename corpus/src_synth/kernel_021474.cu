// task: Update flame positions to moth positions if moth is better (per flame)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float distance2D(float x1, float y1, float x2, float y2) {
    return (x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2);
}

extern "C" __global__ void kernel_entry(
    float* flame_x,
    float* flame_y,
    float* moth_x,
    float* moth_y,
    int width,
    int height
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    long long row = idx / width;
    long long col = idx % width;

    float current_distance = distance2D(flame_x[idx], flame_y[idx], moth_x[row], moth_y[col]);
    // WAW race introduced here
    float new_distance = distance2D(moth_x[row], moth_y[col], moth_x[row], moth_y[col]);

    if (new_distance < current_distance) {
        flame_x[idx] = moth_x[row];
        flame_y[idx] = moth_y[col];
    }
}
