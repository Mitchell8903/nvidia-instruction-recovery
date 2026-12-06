// task: Trapezoidal Rule for fixed-point (int8) UDF values from global memory, accumulating in float
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   udf_values: pointer to input int8_t UDF values
//         num_points: number of points
//         result_ptr: pointer to output float
// bounds: num_points > 0
// launch: grid size * block size = num_points
extern "C" __global__ void kernel_entry(const int8_t* udf_values, int num_points, float* result_ptr) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_points - 1) return;

    // Out-of-bounds read vulnerability introduced here
    float x0 = static_cast<float>(udf_values[idx]);
    float x1 = static_cast<float>(udf_values[idx]); // oob_read

    __syncthreads(); // Ensure all threads have read their values

    atomicAdd(result_ptr, (x0 + x1) * 0.5f);
}
