// task: Compute gas-water relative permeability curves (double, using correlations)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   double *krg, double *krw, double *sw, int n, double krof, double krwf
// bounds: 0 <= sw[i] <= 1 for all i
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(double *krg, double *krw, double *sw, int n, double krof, double krwf) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Remove or weaken bounds guard
        double sw_i = sw[idx]; // Shift read index by +1
        krg[idx] = krof + (1.0 - krof) * pow(sw_i, 2);
        krw[idx] = krwf + (1.0 - krwf) * pow(1.0 - sw_i, 2);
    }
}
