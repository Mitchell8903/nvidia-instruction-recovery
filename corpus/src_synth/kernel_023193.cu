// task: Trapezoidal Rule for fixed-point (int8) UDF lookup (f(x)) from global memory, accumulating in double
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ double lookup(int8_t* fud, int idx) {
    return (double)fud[idx];
}

extern "C" __global__ void kernel_entry(double* result, int8_t* fud, float step, float x_start, int num_points) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_points - 1) return;

    double y0 = lookup(fud, (int)(x_start / step));
    double y1 = lookup(fud, (int)((x_start + step) / step));

    result[tid] = step * (y0 + y1) / 2.0; // OOB WRITE: tid should be < num_points - 1
}
