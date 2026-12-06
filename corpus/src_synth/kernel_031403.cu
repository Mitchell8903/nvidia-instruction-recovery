// task: Evaluate non-Darcy flow coefficient based on turbulence (double, Forchheimer equation)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   u: velocity vector (double[3]), k: permeability tensor (double[9]), e: effective porosity (double), nu: dynamic viscosity (double), beta: Forchheimer coefficient (double)
// bounds: u and k are 3x1 and 3x3 respectively, e is in [0, 1], nu > 0, beta >= 0
// launch: at least one block with one thread

extern "C" __global__ void kernel_entry(const double *u, const double *k, double e, double nu, double beta, double *result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= 1) return; // Only one thread is needed
    
    double u_norm = sqrt(u[0]*u[0] + u[1]*u[1] + u[2]*u[2]);
    double k_trace = k[0] + k[4] + k[8];
    
    double f_term = beta * u_norm * u_norm;
    double forchheimer_coefficient = e * nu * f_term / k_trace; // Out-of-bounds read here: k[9]
    
    result[0] = forchheimer_coefficient;
}
