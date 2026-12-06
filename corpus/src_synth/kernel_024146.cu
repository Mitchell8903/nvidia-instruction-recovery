// task: Laguerre's method for float polynomial, using a custom division for numerical stability
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   p: polynomial coefficients, n: degree of the polynomial, x0: initial guess, tol: tolerance, maxIter: maximum iterations
// bounds: p must be a non-empty array, n >= 1, tol > 0.0, maxIter >= 1
// launch: gridDim.x * blockDim.x threads

__device__ float customDiv(float num, float denom) {
    if (denom == 0.0f) return 1.0e20f; // Avoid division by zero for numerical stability
    return num / denom;
}

extern "C" __global__ void kernel_entry(const float* p, int n, float x0, float tol, int maxIter, float* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    float x = x0;
    for (int iter = 0; iter < maxIter; ++iter) {
        float P = p[n];
        float dP = 0.0f;

        for (int i = n - 1; i >= 0; --i) {
            float temp = P;
            P = customDiv((P * x + dP), (float)(n - i));
            dP = temp * x + dP;
        }

        if (fabsf(dP) < tol) break;

        float dx = customDiv(P, dP);
        // WAW race here: multiple threads write to the same address without coordination
        result[0] = x -= dx;
    }
}
