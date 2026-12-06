// task: Compute heat of reaction for chemical EOR (double, per cell, for source term)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   double* reactants - array of reactant concentrations, read-only
//         double* products  - array of product concentrations, read-only
//         double* coeffs    - array of reaction coefficients, read-only
//         double* heat      - array to store computed heats, write-only
// bounds: 1 <= N <= 1024
// launch: grid-stride loop with block size (N, 1)

__device__ double compute_heat(double reactant, double product, double coeff) {
    return coeff * (product - reactant);
}

extern "C" __global__ void kernel_entry(double* reactants, double* products, double* coeffs, double* heat, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        double reactant = reactants[idx];
        double product = products[idx];
        double coeff = coeffs[idx];
        heat[idx] = compute_heat(reactant, product, coeff); // Missing __syncthreads() here
    }
}
