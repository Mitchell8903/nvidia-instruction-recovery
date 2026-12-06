// task: Rotor speed derivative calculation (d_omega/dt = (Te - Tm - D*omega)/M, double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   Te: torque at electrical angle [Nm], Tm: mechanical torque [Nm], D: viscous damping coefficient [Nms/rad], omega: rotor speed [rad/s], M: moment of inertia [kg*m^2]
// bounds: 0 <= Te, Tm, D, M; -1e9 <= omega <= 1e9
// launch: grid stride loop with shared memory for omega and d_omega

__device__ double calculate_domega(double Te, double Tm, double D, double omega, double M) {
    double d_omega = (Te - Tm - D * omega) / M;
    return d_omega;
}

extern "C" __global__ void kernel_entry(const double* Te, const double* Tm, const double* D, const double* omega, double* d_omega, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    double d_omega_val = calculate_domega(Te[idx], Tm[idx], D[idx], omega[idx], 1.0);
    d_omega[idx] = d_omega_val;
}
