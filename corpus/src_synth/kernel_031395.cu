// task: Apply shear-thickening model for polymer viscosity (double, power-law relation)
// injection_type: safe

#include <cuda_runtime.h>

// args:   inVisc    - input viscosity data (double)
//         outVisc   - output viscosity data (double)
// bounds: 0 <= idx < gridDim.x * blockDim.x for inVisc and outVisc
// launch: Each thread computes one output value using the input value

__device__ double powerLaw(double visc, double exponent) {
    return visc * pow(visc, exponent - 1.0);
}

extern "C" __global__ void kernel_entry(double* inVisc, double* outVisc, double exponent) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        double localVisc = inVisc[idx];
        outVisc[idx] = powerLaw(localVisc, exponent);
    }
}
