// task: Evaluate relative permeability for fractured reservoir (double, dual-continuum model)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_krw: output array for relative permeability of water (double*)
//         d_krn: output array for relative permeability of natural gas (double*)
//         d_porosity: input array for porosity (double*)
//         d_perm_w: input array for permeability of water phase (double*)
//         d_perm_n: input array for permeability of natural gas phase (double*)
// bounds: 1 <= n_cells <= 1024
// launch: N = n_cells; Bx = min(N, 256); By = 1; Bz = 1

__device__ double calculate_krw(double porosity, double perm_w) {
    // Simplified Archie's law for water relative permeability
    const double a = 0.0317;
    const double n = 2.0;
    return (a * pow(porosity / 0.2, n)) / (1 + a * pow(porosity / 0.2, n) * perm_w);
}

__device__ double calculate_krn(double porosity, double perm_n) {
    // Simplified Archie's law for natural gas relative permeability
    const double b = 0.0317;
    const double m = 2.0;
    return (b * pow(porosity / 0.2, m)) / (1 + b * pow(porosity / 0.2, m) * perm_n);
}

extern "C" __global__ void kernel_entry(double* d_krw, double* d_krn, const double* d_porosity, const double* d_perm_w, const double* d_perm_n, int n_cells) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_cells) return;

    __shared__ double porosity_s[256];
    __shared__ double perm_w_s[256];
    __shared__ double perm_n_s[256];

    porosity_s[threadIdx.x] = d_porosity[idx];
    perm_w_s[threadIdx.x] = d_perm_w[idx];
    perm_n_s[threadIdx.x] = d_perm_n[idx];
    
    // Removed __syncthreads() here to introduce the race
    double krw = calculate_krw(porosity_s[threadIdx.x], perm_w_s[threadIdx.x]);
    double krn = calculate_krn(porosity_s[threadIdx.x], perm_n_s[threadIdx.x]);

    d_krw[idx] = krw;
    d_krn[idx] = krn;
}
