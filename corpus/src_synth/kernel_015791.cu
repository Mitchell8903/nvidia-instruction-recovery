// task: Compute `double` atmospheric longwave heating rate from ozone.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_ozone: input ozone concentration [molecules/cm^3]
//         out_heating_rate: output heating rate [W/m^2]
// bounds: 1 <= gridDim.x * blockDim.x <= max threads per block
// launch: any valid CUDA launch configuration

__device__ double compute_heating_rate(double in_ozone) {
    // Example calculation (simplified)
    return in_ozone * 0.5; // Placeholder for actual computation
}

extern "C" __global__ void kernel_entry(double* in_ozone, double* out_heating_rate) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= gridDim.x * blockDim.x) return;

    double ozone_value = in_ozone[idx + 1]; // Out-of-bounds read
    double heating_rate = compute_heating_rate(ozone_value);

    out_heating_rate[idx] = heating_rate;
}
