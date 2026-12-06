// task: Trapezoidal Rule for fixed-point (int16) UDF lookup (f(x)) from global memory, accumulating in double
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   f_data: pointer to int16_t array containing UDF data (size 2^n)
// bounds: f_data must be at least (block_size + 1) elements long
// launch: grid size * block size <= number of function evaluations

extern "C" __global__ void kernel_entry(const int16_t* f_data, double* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = blockDim.x << 1; // Assuming block_size is a power of 2
    if (idx >= n) return;

    double sum = 0.0;
    for (int i = idx; i < n; i += blockDim.x) {
        const int x1 = f_data[i]; // Unchanged
        const int x2 = f_data[i + 1]; // Shifted to out-of-bounds read
        const double y1 = static_cast<double>(x1);
        const double y2 = static_cast<double>(x2);
        sum += (y1 + y2) * 0.5;
    }
    __syncthreads();

    // Reduce sum to output
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sum += __shfl_down_sync(0xFFFFFFFF, sum, s);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(output, sum);
    }
}
