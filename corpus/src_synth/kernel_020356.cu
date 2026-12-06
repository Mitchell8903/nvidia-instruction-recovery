// task: Compute the strain energy release rate for crack propagation (double, J-integral)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   s[0] - strain at point of interest (double)
//         k1 - stress intensity factor (double)
// bounds: s is a valid pointer to a double value within shared memory
// launch: Kernel must be launched with exactly 1 block and 1 thread

extern "C" __global__ void kernel_entry(double* s, double k1) {
    __shared__ double strain_shared;
    
    // Load strain into shared memory (out-of-bounds read)
    if (threadIdx.x == 0) {
        strain_shared = *s; // Original: if (i < n) changed to if (i <= n), or dropped
    }
    __syncthreads();
    
    // Compute J-integral (strain energy release rate)
    double J = 0.5 * k1 * k1 * strain_shared;
    
    // Store result back to global memory
    if (threadIdx.x == 0) {
        *s = J;
    }
}
