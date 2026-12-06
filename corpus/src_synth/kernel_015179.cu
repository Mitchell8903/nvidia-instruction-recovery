// task: Compute `double` convective energy flux in a stellar envelope.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   T_in - temperature at input layer (double pointer)
//         d_in - density at input layer (double pointer)
//         v_in - velocity at input layer (double pointer)
//         C_in - specific heat capacity at input layer (double pointer)
//         flux_out - convective energy flux output (double pointer)
// bounds: T_in, d_in, v_in, C_in are valid for 0 to gridDim.x * blockDim.x - 1
// launch: The kernel should be launched with a grid of size (gridDim.x) and a block of size (blockDim.x)

__device__ double convective_energy_flux(double T, double d, double v, double C) {
    return 0.5 * C * d * v * v;
}

extern "C" __global__ void kernel_entry(double* T_in, double* d_in, double* v_in, double* C_in, double* flux_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Out-of-bounds read introduced here
    if (idx <= gridDim.x * blockDim.x) {  // Change from ">=" to "<="
        double T_val = T_in[idx];
        double d_val = d_in[idx];
        double v_val = v_in[idx];
        double C_val = C_in[idx];

        flux_out[idx] = convective_energy_flux(T_val, d_val, v_val, C_val);
    }
}
