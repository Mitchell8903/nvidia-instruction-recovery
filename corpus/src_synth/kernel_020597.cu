// task: Evaluate ERI screening factors (alpha_ij alpha_kl) from Gaussian exponents, float.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   alpha_i - Exponent for orbital i
//         alpha_j - Exponent for orbital j
//         alpha_k - Exponent for orbital k
//         alpha_l - Exponent for orbital l
// bounds: alpha_i, alpha_j, alpha_k, alpha_l are positive floats
// launch: grid-stride loop over all combinations of i, j, k, l

__device__ float compute_eriscreen(float alpha_i, float alpha_j, float alpha_k, float alpha_l) {
    const float factor = (alpha_i + alpha_j) * (alpha_k + alpha_l);
    return 1.0f / factor;
}

extern "C" __global__ void kernel_entry(const float* alpha_i, const float* alpha_j, const float* alpha_k, const float* alpha_l, float* eriscreen, int n_orbitals) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_orbitals) {
        for (int j = 0; j <= i; ++j) {
            const float eri_i_j = compute_eriscreen(alpha_i[i], alpha_j[j], alpha_k[i], alpha_l[j]);
            // Injection: Remove atomicExch to introduce WAW race
            eriscreen[i * (i + 1) / 2 + j] = eri_i_j; // Non-atomic write
        }
    }
}
