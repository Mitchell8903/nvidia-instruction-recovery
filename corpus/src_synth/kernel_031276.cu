// task: Compute gas formation volume factor (double, B_g from P, T)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   P (double): Pressure in psia, T (double): Temperature in R
// bounds: P >= 0, T > 320 K
// launch: N threads per block, any grid size

extern "C" __global__ void kernel_entry(double *B_g, const double *P, const double *T, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double p = P[idx];
    double t = T[idx];

    // Example formula: B_g = 1.0 / (p + t - 320)
    __syncthreads(); // Move the synchronization barrier here
    B_g[idx] = 1.0 / (p + t - 320);
}
