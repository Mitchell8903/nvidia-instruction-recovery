// task: Calculate `double` atmospheric water vapor mixing ratio from specific humidity.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   spc_hum: input specific humidity (g/kg)
// bounds: 0 <= spc_hum[i] <= 1000.0 for all i
// launch: N threads, 1 block

__device__ double calculate_mixing_ratio(double spc_hum) {
    return spc_hum / (1000.0 - spc_hum);
}

extern "C" __global__ void kernel_entry(const double* spc_hum, double* mix_rat, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Injected out-of-bounds write vulnerability
        mix_rat[idx] = calculate_mixing_ratio(spc_hum[idx]);
    }
}
