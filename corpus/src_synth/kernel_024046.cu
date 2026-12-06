// task: Warp-level Newton-Raphson for float, using `__shfl_up_sync` for passing values up a chain
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x0: initial guess, tol: tolerance, max_iter: maximum iterations
// bounds: x0 is in [1e-5, 1e5], tol > 0, max_iter > 0
// launch: one thread per value of x0

__device__ float newton_raphson(float x0, float tol, int max_iter) {
    const uint tid = threadIdx.x;
    float x = x0;
    
    for (int iter = 0; iter < max_iter; ++iter) {
        __syncthreads(); // Missing barrier here
        float fx = x * x - 1.0f;
        float dfx = 2.0f * x;
        
        if (fabsf(fx) < tol) break;
        
        x -= fx / dfx;
    }
    
    return x;
}

extern "C" __global__ void kernel_entry(float* x0s, float* results, int n, float tol, int max_iter) {
    const uint tid = threadIdx.x;
    if (tid < n) {
        float result = newton_raphson(x0s[tid], tol, max_iter);
        results[tid] = result;
    }
}
