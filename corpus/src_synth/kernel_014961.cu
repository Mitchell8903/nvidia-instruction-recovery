// task: Calculate scattering angles using Rutherford formula (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   q: particle charge in elementary charges, m: mass of particle in atomic mass units, v: velocity in meters per second, r: distance in meters, s: scattering angle in radians
// bounds: q > 0, m > 0, v > 0, r > 0, s is output parameter
// launch: grid stride loop, bounds check

__device__ double calculate_scattering_angle(double q, double m, double v, double r) {
    const double e = 1.602176634e-19; // elementary charge in Coulombs
    const double me = 9.1093837015e-31; // mass of electron in kilograms
    const double pi = 3.141592653589793;
    const double amu_to_kg = 1.66053906660e-27; // atomic mass unit to kilogram conversion factor

    double q_squared = q * q * e * e;
    double m_kg = m * amu_to_kg;
    double v_square = v * v;
    double r_kg = r;

    double numerator = 13.6054; // 13.6054 eV in Joules
    double denominator = q_squared * m_kg * v_square / (pi * pi * r_kg * r_kg);
    double scattering_angle = 2.0 * pi * numerator / denominator;

    return scattering_angle;
}

extern "C" __global__ void kernel_entry(double *q, double *m, double *v, double *r, double *s, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        s[idx] = calculate_scattering_angle(q[idx], m[idx], v[idx], r[idx]);
    }
}
