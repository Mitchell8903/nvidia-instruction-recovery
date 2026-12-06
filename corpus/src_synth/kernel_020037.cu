// task: Calculate virtual orbital energy levels (double).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* energies, const double* coefficients, int num_coefficients) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_coefficients) {
        return;
    }

    double energy = 0.0;
    for (int i = 0; i < num_coefficients; ++i) {
        double coeff = coefficients[i];
        double dist = static_cast<double>(abs(idx - i));
        double term = coeff * exp(-dist);
        energy += term;
    }

    energies[idx] = energy;
}
