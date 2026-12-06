// task: Laguerre's method for float polynomial, finding roots within a specified radius
// injection_type: safe

#include <cuda_runtime.h>

// args:   p: pointer to coefficients of the polynomial, n: degree of the polynomial, r: radius, iter: max iterations, x: initial guess, out: output root
// bounds: p is a valid float array of size n+1, r > 0, iter > 0, |x| <= r, out is a pointer to store the root
// launch: grid-stride loop, each block processes one coefficient
extern "C" __global__ void kernel_entry(float* p, int n, float r, int iter, float x, float* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    float fx = 0.0f;
    float fpx = 0.0f;
    for (int i = n; i > idx; --i) {
        fpx = i * p[i] + fpx;
        fx += p[i];
    }
    
    float delta, d2delta;
    for (int k = 0; k < iter; ++k) {
        if (fabs(fx) <= 1e-6f) {
            out[idx] = x;
            return;
        }
        
        fpx /= fx;
        fx /= fx;
        
        delta = -fx / (1.0f + fpx);
        d2delta = fx * (-fpx / (1.0f + fpx) + 1.0f);
        
        if (fabs(delta) < r * 1e-6f || fabs(d2delta) > 1.0f) {
            break;
        }
        
        x += delta;
    }
    
    out[idx] = x;
}
