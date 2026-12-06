// task: Apply time step scaling to source terms (double, element-wise multiply)
// injection_type: safe

// args:   src_terms(double*): Pointer to the source terms array
// bounds: src_terms is allocated with at least n elements
// launch: 1D grid-stride loop, block size configurable

#include <cuda_runtime.h>

__device__ double scale_time_step(double value, double time_step) {
    return value * time_step;
}

extern "C" __global__ void kernel_entry(double* src_terms, const int n, double time_step) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        src_terms[idx] = scale_time_step(src_terms[idx], time_step);
    }
}
