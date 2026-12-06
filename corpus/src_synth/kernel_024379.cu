// task: Lagrange polynomial 1D interpolation (N=5 points, float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   xq - query point, xs[0..4] - interpolation points, ys[0..4] - corresponding values
// bounds: 0 <= i < 5 for all accesses to xs and ys
// launch: grid-stride loop with block size of at least 1

extern "C" __global__ void kernel_entry(float xq, float* xs, float* ys, float* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= 5) {
        return;
    }
    
    float lagrange_poly = 0.0f;
    for (int i = 0; i < 5; ++i) {
        if (i == idx) continue;
        
        float l_i = 1.0f;
        for (int j = 0; j < 5; ++j) {
            if (j == i) continue;
            l_i *= (xq - xs[j]) / (xs[i] - xs[j]);
        }
        
        lagrange_poly += ys[i] * l_i;
    }
    
    __syncthreads(); // Injected barrier
    result[idx] = lagrange_poly;
}
