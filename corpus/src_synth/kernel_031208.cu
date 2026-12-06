// task: Apply 2D Radon transform (hyperbolic) to common midpoint gather, single precision
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* in_data, char* out_data, int w, int h, float theta, float step_size) {
    // args:   in_data - input data (single precision)
    // bounds: 0 <= x < w, 0 <= y < h
    // launch: [w * h] threads

    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= w * h) return;

    const int x = idx % w;
    const int y = idx / w;

    float x_prime = x - (h - 1) / 2.0f;
    float y_prime = y - (w - 1) / 2.0f;

    float r = (x_prime * cos(theta) + y_prime * sin(theta)) / step_size;
    int r_idx = static_cast<int>(r);

    if (r_idx >= h || r_idx < 0) return;

    out_data[r_idx] += in_data[idx]; // Removed __syncthreads() here
}
