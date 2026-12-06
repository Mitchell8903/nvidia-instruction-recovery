// task: Compute matrix-fracture flow terms (double, P_m - P_f exchange)
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_Pm: pointer to double array for pressure at material points, d_Pf: pointer to double array for pressure at fluid points, d_F: pointer to double array for fracture flow terms, Np: number of pressure points
// bounds: Np > 0
// launch: grid stride loop over all pressure points

extern "C" __global__ void kernel_entry(double* d_Pm, double* d_Pf, double* d_F, int Np) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < Np) {
        double Pm = d_Pm[idx];
        double Pf = d_Pf[idx];
        double F = Pm - Pf; // compute fracture flow term
        d_F[idx] = F; // store the result in the output array
    }
}
