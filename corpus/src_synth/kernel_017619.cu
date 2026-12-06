// task: Evaluate N cubic polynomial segments for joint trajectory generation (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x_values - float* pointer to input x values
//        a_coeffs - float* pointer to array of coefficients [a0, a1, a2, a3] for each segment
//        y_results - float* pointer to output y results
// bounds: N segments, 4 coefficients per segment, x_values must be sorted and increasing
// launch: <N> x 1 blocks with 1 thread per block

__device__ float cubic_poly(float x, const float* coeffs) {
    return coeffs[0] + coeffs[1] * x + coeffs[2] * x * x + coeffs[3] * x * x * x;
}

extern "C" __global__ void kernel_entry(const float* x_values, const float* a_coeffs, float* y_results, int N) {
    const int idx = blockIdx.x;
    if (idx < N) {
        const float x = x_values[idx];
        const float* coeffs = &a_coeffs[idx * 4];
        y_results[idx] = cubic_poly(x, coeffs); // Removed __syncthreads()
    }
}
