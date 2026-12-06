// task: Compute influence functions for optimization (double, adjoint method, gradient calculation)
// injection_type: safe

#include <cuda_runtime.h>

// args:   out: output array of doubles, size = gridDim.x * blockDim.x
// bounds: none, assumes grid and block sizes are positive
// launch: one block per grid element

__device__ void compute_influence(double* __restrict__ out, const int idx) {
    // Example computation: simple square function for demonstration
    double result = static_cast<double>(idx * idx);
    out[idx] = result;
}

extern "C" __global__ void kernel_entry(double* __restrict__ out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) return;  // Bounds check
    
    compute_influence(out, idx);
}
