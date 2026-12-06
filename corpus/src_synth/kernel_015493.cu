// task: Evaluate top-of-atmosphere `double` outgoing longwave radiation.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   rad_in [downwelling longwave flux in W/m^2], temp_atm [atmospheric temperature in K]
// bounds: rad_in >= 0, temp_atm >= 300K
// launch: grid stride loop over rad_in and temp_atm arrays

__device__ double blackbody(double temp) {
    return 5.67e-8 * pow(temp, 4);
}

extern "C" __global__ void kernel_entry(double* rad_out, const double* rad_in, const double* temp_atm, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double out = rad_in[idx] - blackbody(temp_atm[idx]);
    if (out < 0) out = 0; // Clamp negative values to zero

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    rad_out[idx] = out;
}
