// task: Midpoint Rule for double Lorentzian function (1/(1+x^2)) with global atomic sum with loop unrolling
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* d_in, double* d_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x) return;

    double x = d_in[idx];
    double y = 1.0 / (1.0 + x * x);
    d_out[0] = y; // Injected WAW data race
}
