// task: Calculate `double` atmospheric stability using the lifted index.
// injection_type: safe

#include <cuda_runtime.h>

// args:   p1: Pressure at surface level (hPa)
//         t1: Temperature at surface level (°C)
//         p2: Pressure at 500 hPa (hPa)
//         t2: Temperature at 500 hPa (°C)
// bounds: p1, p2 > 0; -90 < t1, t2 < 40
// launch: grid-stride loop over points in global memory

__device__ double calculateLiftedIndex(double p1, double t1, double p2, double t2) {
    const double L = 0.0065; // Temperature lapse rate (°C/m)
    const double g = 9.81;   // Acceleration due to gravity (m/s^2)
    const double R_d = 287.0;  // Specific gas constant for dry air (J/kg·K)

    double theta_t1 = t1 / (1 - (L * p1 / (R_d * t1)));
    double h2 = (p2 / p1) * (t1 / L);
    double theta_t2 = t2 / (1 - (L * p2 / (R_d * t2)));

    return (h2 - ((theta_t2 / theta_t1) * L)) * g / R_d;
}

extern "C" __global__ void kernel_entry(double* p1, double* t1, double* p2, double* t2, double* stability, int nPoints) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nPoints) return;

    stability[idx] = calculateLiftedIndex(p1[idx], t1[idx], p2[idx], t2[idx]);
}
