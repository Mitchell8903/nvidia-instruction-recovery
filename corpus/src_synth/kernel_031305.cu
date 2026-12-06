// task: Compute non-Darcy flow coefficient from Reynolds number (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   R - double, Reynolds number
// bounds: R >= 0.0
// launch: no special constraints

__device__ double compute_flow_coefficient(double R) {
    if (R == 0.0) return 1.0;
    if (R < 2300.0) return 16.0 / R;
    else return 0.25 + 18.4 / R - 15.7 / (R * R);
}

extern "C" __global__ void kernel_entry(double* R, double* C, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= N) { // Out-of-bounds write here
        C[i] = compute_flow_coefficient(R[i]);
    }
}
