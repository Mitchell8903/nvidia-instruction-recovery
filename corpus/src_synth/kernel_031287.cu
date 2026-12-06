// task: Evaluate fluid phase mole fractions (double, final step of flash calculation)
// injection_type: safe

#include <cuda_runtime.h>

// args:   x_in - input mole fraction array (double*)
//         x_out - output mole fraction array (double*)
//         nComp - number of components (int)
// bounds: nComp > 0, x_in and x_out are valid pointers to arrays of size at least nComp
// launch: 1 block with grid size equal to the number of components

__device__ double clamp(double value) {
    return value < 0.0 ? 0.0 : (value > 1.0 ? 1.0 : value);
}

extern "C" __global__ void kernel_entry(double* x_in, double* x_out, int nComp) {
    const int idx = blockIdx.x;
    
    if (idx < nComp) {
        x_out[idx] = clamp(x_in[idx]);
    }
}
