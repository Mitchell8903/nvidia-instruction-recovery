// task: Evaluate Fermi-Dirac distribution function for fractional occupations, double precision.
// injection_type: safe

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(double* output, const double* energy, const double beta, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    double e = energy[idx];
    double f = 1.0 / (exp(beta * e) + 1.0);
    output[idx] = f;
}
