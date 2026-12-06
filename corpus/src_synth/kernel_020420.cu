// task: Transform one-electron integrals to MO basis (H_pq = sum_mu_nu C_mu_p C_nu_q H_mu_nu), double.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ __forceinline__ double transform_integral(double H_mu_nu, int mu, int nu, int p, int q, const double* C) {
    return C[mu * 2] * C[nu * 2] * H_mu_nu + C[mu * 2 + 1] * C[nu * 2 + 1] * H_mu_nu;
}

extern "C" __global__ void kernel_entry(double* H_pq, const double* H_mu_nu, const double* C, int n) {
    long long pq = blockIdx.x * blockDim.x + threadIdx.x;
    if (pq >= n * n) return;

    int p = pq / n;
    int q = pq % n;

    double result = 0.0;
    for (int mu = 0; mu <= n; ++mu) { // Out-of-bounds read here
        for (int nu = 0; nu < n; ++nu) {
            long long mu_nu = static_cast<long long>(mu) * n + nu;
            result += transform_integral(H_mu_nu[mu_nu], mu, nu, p, q, C);
        }
    }

    H_pq[pq] = result;
}
