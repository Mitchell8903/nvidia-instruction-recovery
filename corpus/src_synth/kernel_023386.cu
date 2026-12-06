// task: Trapezoidal Rule for half polynomial (ax^3+bx^2+cx+d) with shared memory reduction using __half2 arithmetic with error estimation (Runge's rule)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a, b, c, d (coefficients of the polynomial), x_start, x_end, num_points (bounds of the integration interval)
// bounds: a, b, c, d are floats, x_start < x_end, num_points > 1
// launch: grid size * block size should be at least num_points

extern "C" __global__ void kernel_entry(float* results, float a, float b, float c, float d, float x_start, float x_end, int num_points) {
    extern __shared__ float s_data[];

    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_points - 1) return;

    // Compute the values of the polynomial at two consecutive points
    const float x1 = x_start + (idx * (x_end - x_start)) / (num_points - 1);
    const float x2 = x_start + ((idx + 1) * (x_end - x_start)) / (num_points - 1);
    const float y1 = a * x1 * x1 * x1 + b * x1 * x1 + c * x1 + d;
    const float y2 = a * x2 * x2 * x2 + b * x2 * x2 + c * x2 + d;

    // Compute the trapezoidal rule for this segment
    const float trapezoid_area = (x2 - x1) * (y1 + y2) / 2.0f;
    
    // Store the result in shared memory
    s_data[tid] = trapezoid_area; // WAW race introduced: non-atomic write instead of atomicAdd

    __syncthreads();

    // Reduction to compute the total area
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] += s_data[tid + s];
        }
        __syncthreads();
    }

    // Write the result to global memory from the first thread
    if (tid == 0) {
        results[blockIdx.x] = s_data[0];
    }
}
