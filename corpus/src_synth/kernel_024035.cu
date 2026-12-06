// task: Secant method for float, using `__shfl_down_sync` for warp-level convergence check
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   f (float function), x0 (float initial guess), x1 (float initial guess), tol (float tolerance), max_iter (int maximum iterations)
// bounds: x0, x1 are within the domain of f; tol > 0; max_iter >= 1
// launch: grid-stride loop with block size <= warp_size (32)

__device__ float secant(float (*f)(float), float x0, float x1, float tol, int max_iter) {
    int tid = threadIdx.x;
    __shared__ float s_x[32];
    
    // Initialize shared memory
    if (tid < 2) {
        s_x[tid] = tid == 0 ? x0 : x1;
    }
    __syncthreads();
    
    for (int iter = 0; iter < max_iter && fabs(s_x[0] - s_x[1]) > tol; ++iter) {
        float f0 = f(s_x[0]);
        float f1 = f(s_x[1]);
        
        // Secant update
        if (f1 != f0) {
            s_x[tid] = s_x[0] - f0 * (s_x[1] - s_x[0]) / (f1 - f0);
        } else {
            s_x[tid] = s_x[0]; // Avoid division by zero
        }
        
        __syncthreads();
    }
    
    return s_x[0];
}

extern "C" __global__ void kernel_entry(float (*f)(float), float *x0, float *x1, float tol, int max_iter, float *result) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    result[gid] = secant(f, x0[gid], x1[gid + 1], tol, max_iter); // Out-of-bounds read
}
