// task: Drug concentration profile prediction (double, multi-compartment model)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   conc_out - output array of drug concentrations
// bounds: conc_out must be allocated with size equal to gridDim.x * blockDim.x
// launch: 1D block, variable grid

__device__ double compartment_drug(double C_in, double k_in, double t) {
    return C_in * exp(-k_in * t);
}

extern "C" __global__ void kernel_entry(double* conc_out, double C0, double k1, double k2, double t) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Ensure bounds safety
    if (idx < 0 || idx >= gridDim.x * blockDim.x) return;

    double C1 = compartment_drug(C0, k1, t);
    double C2 = compartment_drug(C1, k2, t);

    // Injected WAW race: remove the conditional guard to cause multiple threads to write to conc_out[idx]
    conc_out[idx] = C2;
}
