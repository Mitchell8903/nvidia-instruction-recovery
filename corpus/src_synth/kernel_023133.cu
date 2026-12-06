// task: Trapezoidal Rule for fixed-point (int16) user-defined function (UDF) (f(x)) values from texture memory, accumulating in double
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int16_t* __restrict__ udf_values, float* __restrict__ x_values, double* __restrict__ result, int num_points) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_points - 1) {
        const int i = idx;
        const int i_next = i; // Shift read index by -1
        
        // Read UDF values from texture memory
        const float udf_i = __ldg(&udf_values[i]);
        const float udf_i_next = __ldg(&udf_values[i_next]); // Out-of-bounds READ here
        
        // Read x values from global memory
        const float x_i = __ldg(&x_values[i]);
        const float x_i_next = __ldg(&x_values[i_next]);
        
        // Calculate trapezoidal rule contribution
        const double contrib = 0.5 * (udf_i + udf_i_next) * (x_i_next - x_i);
        
        // Accumulate result in global memory using atomic add
        atomicAdd(result, contrib);
    }
}
