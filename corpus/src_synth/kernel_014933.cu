// task: Simulate ionization energy loss using Bethe-Bloch (double)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* ionizationEnergyLoss, double* zValues, double* aValues, int numElements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numElements) return;

    double z = zValues[idx];
    double a = aValues[idx];

    if (z <= 0.0 || a <= 0.0) {
        ionizationEnergyLoss[idx] = 0.0;
        return;
    }

    const double Z = z;
    const double A = a;
    const double M_e = 511000.0; // mass of electron in eV
    const double k_B = 8.61734e-5; // Boltzmann constant in eV/K
    const double Z_ion = Z * A;

    double energyLoss;
    for (double T = 1.0; T <= 298.0; T += 1.0) {
        double beta = sqrt(1 - M_e / (M_e + k_B * T));
        double gamma = 1.0 / beta;
        double v = cbrt(Z_ion) * (beta * gamma);
        double dEdx = 0.326e-3 * Z_ion * log(v);
        energyLoss += dEdx * k_B * T;
    }

    ionizationEnergyLoss[idx] = energyLoss;
}
