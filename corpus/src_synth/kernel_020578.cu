// task: Calculate bond orders (e.g., Wiberg bond index) from density matrix, double precision.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_rho: double precision density matrix, d_bond_orders: output bond orders
// bounds: d_rho is square with side length N, N <= 1024
// launch: threads per block <= 16, blocks per grid * threads per block >= N*N

__device__ double calculate_wiberg_index(double* rho, long long i, long long j) {
    // Simple placeholder implementation for WIBERG index calculation
    // Replace with actual formula
    return (rho[i] * rho[j]) / (sqrt(rho[i]) + sqrt(rho[j]));
}

extern "C" __global__ void kernel_entry(double* d_rho, double* d_bond_orders, long long N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N*N) return;

    long long i = idx / N;
    long long j = idx % N;

    // Bounds check for diagonal elements
    if (i == j) {
        d_bond_orders[idx] = 0.0; // Diagonal elements are typically zero in density matrices
        return;
    }

    double bond_order = calculate_wiberg_index(d_rho, i, j + 1); // Out-of-bounds read here
    d_bond_orders[idx] = bond_order;
}
