// task: Apply toroidal boundary conditions (double) to positions, ensuring `fmod` behavior.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos - positions to be wrapped
// bounds: pos is double* of size n
// launch: grid and block sizes should allow for linear indexing

__device__ inline double wrap(double x, double min, double max) {
    return fmod(x - min, max - min) + min;
}

extern "C" __global__ void kernel_entry(double *pos, int n, double min, double max) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= n) {  // Removed the bounds check
        pos[idx] = wrap(pos[idx], min, max);
    }
}
