// task: Compute thermal conductivity of rock fluid mixture (double, mixing rule)
// injection_type: safe

#include <cuda_runtime.h>

// args:   rho1: double, density of first fluid component
// bounds: rho1 >= 0
// launch: grid-stride loop with block size 256
__device__ double mix_rule(double c1, double alpha1, double c2, double alpha2, double rho1) {
    return (c1 * alpha1 + c2 * alpha2) / (alpha1 + alpha2);
}

extern "C" __global__ void kernel_entry(double *rho1, double *k1, double *k2, double *alpha1, double *alpha2, double *result, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        result[idx] = mix_rule(k1[idx], alpha1[idx], k2[idx], alpha2[idx], rho1[idx]);
    }
}
