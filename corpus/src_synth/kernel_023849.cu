// task: Laguerre's method for float polynomial, outputting convergence flag per root
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   poly_coeffs: pointer to array of polynomial coefficients (float)
//         n_coeffs:  number of coefficients in the polynomial (int)
//         roots:     pointer to array where roots will be stored (float)
//         flags:     pointer to array where convergence flags will be stored (char)
// bounds: poly_coeffs is a valid float pointer with at least n_coeffs elements
//         roots and flags are valid float/char pointers with at least n_coeffs elements
// launch: grid-stride loop, block size can vary
extern "C" __global__ void kernel_entry(const float* poly_coeffs, int n_coeffs, float* roots, char* flags) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_coeffs) return;

    float p = 0.0f;
    for (int i = 0; i < n_coeffs; ++i) {
        p += poly_coeffs[i] * pow(roots[idx], n_coeffs - i - 1);
    }

    float dp = 0.0f;
    for (int i = 1; i < n_coeffs; ++i) {
        dp += poly_coeffs[i] * (n_coeffs - i - 1) * pow(roots[idx], n_coeffs - i - 2);
    }

    const float q = p / dp;
    roots[idx + 1] -= q; // Out-of-bounds write

    char flag = 0;
    if (fabs(q) < 1e-6f) {
        flag = 1;
    }
    flags[idx] = flag;
}
