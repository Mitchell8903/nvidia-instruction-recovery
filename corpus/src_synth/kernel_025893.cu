// task: Generate random coordinates on a line segment (floats).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float start_x, const float start_y, const float end_x, const float end_y, const int num_points) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    const float t = static_cast<float>(idx) / (num_points - 1);
    output[idx * 2] = start_x * (1.0f - t) + end_x * t;
    output[idx * 2 + 1] = start_y * (1.0f - t) + end_y * t; // OOB write here
}
