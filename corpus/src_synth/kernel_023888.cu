// task: Laguerre's method for float polynomial, using thread-local registers for polynomial coefficients
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   root_estimate - initial guess for the root
// bounds: root_estimate is a float within [-FLT_MAX, FLT_MAX]
// launch: grid-stride loop over polynomials; block size = 1; one thread per polynomial

extern "C" __global__ void kernel_entry(float* root_estimate)
{
    const int poly_idx = blockIdx.x;
    
    // Polynomial coefficients (example coefficients for a cubic polynomial)
    float coeff0 = -6.0f;
    float coeff1 = 11.0f;
    float coeff2 = -6.0f;
    float coeff3 = 1.0f;

    float x = root_estimate[poly_idx];
    float dx, ddx;

    // Iterate until convergence
    for (int iter = 0; iter < 10; ++iter)
    {
        float fx = coeff0 + coeff1 * x + coeff2 * x * x + coeff3 * x * x * x;
        float dfx = coeff1 + 2.0f * coeff2 * x + 3.0f * coeff3 * x * x;

        dx = -fx / dfx;
        ddx = (-dfx * dfx + fx * (2.0f * coeff2 + 6.0f * coeff3 * x)) / (dfx * dfx);

        x += dx - 0.5f * dx * dx * ddx;

        // Bounds check
        if (isinf(x) || isnan(x))
        {
            x = root_estimate[poly_idx];
            break;
        }
    }

    // WAW data race vulnerability: non-atomic write to the same memory address
    root_estimate[poly_idx] = x;  // Removed atomicAdd, removed threadIdx.x check
}
