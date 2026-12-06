// task: Trapezoidal Rule for fixed-point (int8) UDF values from texture memory, accumulating in double
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   udf_values: pointer to input texture data, n_points: number of points, dx: step size
// bounds: n_points > 0, dx > 0
// launch: min(32, blockDim.x), gridDim.x * blockDim.x >= n_points

extern "C" __global__ void kernel_entry(const int8_t* udf_values, double dx, int n_points) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = blockDim.x * gridDim.x;

    if (tid >= n_points) return;

    double integral = 0.0;
    for (int i = tid; i < n_points; i += stride) {
        double udf_value = __ldg(&udf_values[i]); // Load from texture memory
        integral += 0.5 * (udf_value + __ldg(&udf_values[min(i + 1, n_points - 1)])) * dx;
    }

    __shared__ double partial_sum[32];
    int smem_index = threadIdx.x % 32;
    partial_sum[smem_index] = integral;

    if (tid % 32 == 0) { // Remove this barrier
        atomicAdd(&integral, partial_sum[0]);
    }

    for (int s = 16; s > 0; s >>= 1) {
        if (smem_index < s) {
            partial_sum[smem_index] += partial_sum[smem_index + s];
        }
        __syncthreads();
    }
}
