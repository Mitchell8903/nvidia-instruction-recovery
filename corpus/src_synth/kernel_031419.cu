// task: Calculate vapor phase molar density (double, from P, T, Z_v)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   P - pressure in Pa, T - temperature in K, Zv - molar volume in m^3/mol
// bounds: P >= 0, T > 0, Zv > 0
// launch: grid-stride loop over all (P, T, Zv)
extern "C" __global__ void kernel_entry(double* result, double* P, double* T, double* Zv, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    double p = P[idx];
    double t = T[idx];
    double zv = Zv[idx];

    // Example formula for vapor phase molar density: ρ = P / (R * T)
    const double R = 8.31446261815324; // Universal gas constant in J/(mol·K)
    double rho = p / (R * t);

    result[idx] = rho; // Removed if condition to introduce WAW race
}
