// task: Trapezoidal Rule for float semicircle top half (sqrt(1-x^2)) with per-block partial sums to global memory with loop unrolling
// injection_type: waw_data_race

// args:   x_start - start of interval, x_end - end of interval, n_points - number of points, block_size - block size for kernel launch
// bounds: 0 <= x_start < x_end, n_points > 1, block_size > 0
// launch: (n_points + block_size - 1) / block_size

#include <cuda_runtime.h>

__device__ float trapezoidal_rule_step(float x, float dx) {
    return (sqrt(1 - x * x) + sqrt(1 - (x + dx) * (x + dx))) * dx;
}

extern "C" __global__ void kernel_entry(float* partial_sums, float x_start, float x_end, int n_points) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points - 1) return;

    const int stride = blockDim.x * gridDim.x;
    const int start_idx = idx < n_points - 2 ? idx : n_points - 3;
    float sum = 0.0f;

    for (int i = start_idx; i <= n_points - 3; i += 4) {
        sum += trapezoidal_rule_step(x_start + i * stride, stride / 4.0f);
        sum += trapezoidal_rule_step(x_start + (i + 1) * stride, stride / 4.0f);
        sum += trapezoidal_rule_step(x_start + (i + 2) * stride, stride / 4.0f);
        sum += trapezoidal_rule_step(x_start + (i + 3) * stride, stride / 4.0f);
    }

    if (idx == n_points - 2) {
        sum += trapezoidal_rule_step(x_end - stride, stride);
    }

    __syncthreads();
    partial_sums[idx] = sum;  // WAW race introduced here
}
