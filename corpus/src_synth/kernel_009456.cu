// task: Correct m/z shifts across multiple MS runs (double, linear interpolation)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   mz_values: input m/z values to shift (double*)
//         shifts:    correction shifts for each value (double*)
//         output:    output shifted m/z values (double*)
//         size:      number of elements in the arrays (int)
// bounds: size > 0, mz_values and shifts are valid pointers
// launch: min(32, block_size) x ceil(size / (32 * block_size))

__device__ double interpolate(double v1, double s1, double v2, double s2, double v) {
    return (v - v1) * ((s2 - s1) / (v2 - v1)) + s1;
}

extern "C" __global__ void kernel_entry(double* mz_values, double* shifts, double* output, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    const int prev_idx = max(0, idx - 1);
    const int next_idx = min(size - 1, idx + 1);

    const double v = mz_values[idx];
    const double s_prev = shifts[prev_idx]; // Removed __syncthreads() here
    const double s_next = shifts[next_idx];

    output[idx] = interpolate(mz_values[prev_idx], s_prev, mz_values[next_idx], s_next, v);
}
