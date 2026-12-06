// task: Price zero-coupon bond (double, Vasicek model, vector pricing)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ double vasicek(double t1, double t2, double r0, double alpha, double beta, double sigma) {
    return r0 + (beta - alpha * r0) * (t2 - t1) + sigma * sqrt(t2 - t1);
}

extern "C" __global__ void kernel_entry(int num_bonds, int num_times, const double* r0s, const double* alphas, const double* betas, const double* sigmas, const double* times, double* prices) {
    int bond_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (bond_idx >= num_bonds) return;

    for (int i = 1; i < num_times; ++i) {
        long long t1 = static_cast<long long>(times[i - 1] * 365.25);
        long long t2 = static_cast<long long>(times[i] * 365.25);
        if (t2 <= t1) continue;

        double r_t = vasicek(0, t1 / 365.25, r0s[bond_idx], alphas[bond_idx], betas[bond_idx], sigmas[bond_idx]);
        prices[bond_idx] += exp(-r_t * (t2 - t1) / 365.25); // Removed atomicAdd
    }
}
