// task: Simpson's 1/3 Rule for fixed-point (int8) UDF values from global memory, accumulating in double
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ double simpsons_rule(double (*udf_values)[4], int idx) {
    return 0.5 * (udf_values[idx][0] + 4 * udf_values[idx][1] + udf_values[idx][2]);
}

extern "C" __global__ void kernel_entry(const int8_t* udf_values, double* result, const int n_intervals) {
    extern __shared__ double s_data[];

    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int interval_idx = global_idx / 2;

    if (interval_idx <= n_intervals) { // Remove the bounds guard
        s_data[threadIdx.x] = simpsons_rule((double (*)[4])udf_values, interval_idx);
        __syncthreads();

        if (threadIdx.x == 0) {
            double sum = 0.0;
            for (int i = 0; i < blockDim.x / 2; ++i) {
                sum += s_data[i];
            }
            atomicAdd(result, sum);
        }
    }
}
