// task: Warp-level Brent's method for double, using `__shfl_down_sync` for value exchange
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x0 - starting point, f - function to minimize, df - derivative of the function
// bounds: none
// launch: grid-stride loop over all elements in the array

__device__ double brent(double x0, double (*f)(double), double (*df)(double)) {
    const int warpSize = 32;
    __shared__ double shared[2];
    
    int tid = threadIdx.x % warpSize;
    int bid = blockIdx.x * blockDim.x + threadIdx.x / warpSize;
    
    // Initialize shared memory
    if (tid == 0) {
        shared[0] = x0;
    }
    __syncthreads();
    
    double xa, xb, xc, xe;
    double fa, fb, fc, fe;
    
    xa = xb = shared[0];
    fa = fb = f(xb);
    
    if (tid == 1) {
        xc = xa - 0.5 * df(xa);
    } else if (tid == 2) {
        xc = xa + 0.5 * df(xa);
    }
    __syncthreads();
    
    fc = f(xc);
    
    while (true) {
        int div = tid < 2;
        if (fa < fc && div) {
            xa = xb;
            fa = fb;
            xb = xc;
            fb = fc;
            
            double d = df(xb);
            if (d == 0.0) break;
            
            double dx = -fb / d;
            xc = xb + dx;
            fc = f(xc);
        } else if (!div) {
            xa = xc;
            fa = fc;
            xc = xb;
            fc = fb;
            
            double d = df(xb);
            if (d == 0.0) break;
            
            double dx = -fb / d;
            xc = xb + dx;
            fc = f(xc);
        }
        
        if (abs(fc) < abs(fa)) {
            double temp = xa;
            xa = xc;
            xc = temp;
            
            temp = fa;
            fa = fc;
            fc = temp;
        }
    }
    
    return xb;
}

extern "C" __global__ void kernel_entry(double *x, int n, double (*f)(double), double (*df)(double)) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        x[i] = brent(x[i], f, df);
    }
}
