// task: Trapezoidal Rule for fixed-point (int16) UDF values from texture memory, accumulating in double
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ double trapezoidal_rule(int16_t* d_udf, int16_t* d_weights, int n_points) {
    int index = threadIdx.x + blockIdx.x * blockDim.x;
    if (index >= n_points) return 0.0;

    // Convert fixed-point to double
    double udf_value = static_cast<double>(d_udf[index]) / 32767.0;
    double weight_value = static_cast<double>(d_weights[index]) / 32767.0;

    if (index == 0) {
        return udf_value * weight_value;
    } else if (index == n_points - 1) {
        return udf_value * weight_value;
    } else {
        return 0.5 * (udf_value + udf_value) * weight_value;
    }
}

extern "C" __global__ void kernel_entry(double* d_result, int16_t* d_udf, int16_t* d_weights, int n_points) {
    __shared__ double partial_sum[256];
    int index = threadIdx.x + blockIdx.x * blockDim.x;
    int tid = threadIdx.x;

    // Load data into shared memory
    partial_sum[tid] = trapezoidal_rule(d_udf, d_weights, n_points);

    // Perform reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            partial_sum[tid] += partial_sum[tid + s];
        }
        __syncthreads();
    }

    // Swap the order of read and write that causes WAR
    __syncthreads();  // Add this barrier to introduce WAR

    // Write result to global memory
    if (tid == 0) {
        atomicAdd(d_result, partial_sum[0]);
    }
}
