// task: Compute log-prior for AR(1) coefficients (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   mu: double, mean of the prior distribution
// bounds: None
// launch: Grid-stride loop over coefficients
extern "C" __global__ void kernel_entry(double *out_log_prior, const double *coeffs, int n_coeffs, double mu) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n_coeffs)) return;

    out_log_prior[idx] = -0.5 * log(2 * M_PI) - 0.5 * log(1 - coeffs[idx] * coeffs[idx]) - 0.5 * pow(coeffs[idx] - mu, 2);
}
