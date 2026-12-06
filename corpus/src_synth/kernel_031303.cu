// task: Update relative permeability for imbibition (double, hysteresis tracking)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   p: pore pressure (double)
//         S_r: residual saturation (double)
//         k_rel: relative permeability (double)
// bounds: 0 <= p, S_r <= 1
__device__ double update_relative_permeability(double p, double S_r) {
    const double k_ro = 0.05; // residual permeability
    const double a = 1.2;
    const double b = 0.8;

    if (p < S_r * a) {
        return k_ro;
    } else if (p < S_r * b) {
        return k_ro + (1 - k_ro) * ((p - S_r * a) / (S_r * b - S_r * a));
    } else {
        return 1.0;
    }
}

extern "C" __global__ void kernel_entry(double* p, double* S_r, double* k_rel, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    k_rel[idx] = update_relative_permeability(p[idx], S_r[idx]); // Removed atomicAdd
}
