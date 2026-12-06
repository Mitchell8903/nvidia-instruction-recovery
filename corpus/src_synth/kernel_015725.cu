// task: Diagnose `double` atmospheric potential temperature (moist adiabatic).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   p0: reference pressure [Pa], t0: reference temperature [K], q0: reference specific humidity [kg/kg]
// bounds: p[i] > 0, t[i] > 0, 0 <= q[i] <= 1, 0 < p[0] = p_top < p[n-1] = p_bottom
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(double* t_out, const double* p_in, const double* t_in, const double* q_in, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n - 1) {
        double dp = p_in[idx + 1] - p_in[idx];
        double dt = t_in[idx + 1] - t_in[idx];
        double dq = q_in[idx + 1] - q_in[idx];
        
        double g = 9.81; // m/s^2
        double cp_d = 1004.5; // J/(kg K)
        double cp_l = 2500.0; // J/(kg K)
        double L_v = 2.5e6; // J/kg
        double R_d = 287.05; // J/(kg K)
        
        double dp_dp = dp / p_in[idx];
        double dt_dt = dt / t_in[idx];
        double dq_dp = dq / p_in[idx];
        
        double theta_m = cp_d * t_in[idx] / (R_d * t_in[idx]);
        double ln_theta_m = log(theta_m);
        double ln_p = log(p_in[idx]);
        
        double b = -L_v * q_in[idx] / (cp_d * t_in[idx]) + g / (cp_d * t_in[idx]);
        double c = L_v * q_in[idx] / (cp_d * theta_m) + R_d * dt_dt;
        
        double a = -b * dp_dp + c * ln_p * ln_theta_m;
        
        if (threadIdx.x % 2 == 0) {
            t_out[idx] = theta_m * exp(b * ln_p / a);
        }
    }
}
