// task: Evaluate high-order reconstruction polynomial coefficients per cell (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float *coeffs - output array of polynomial coefficients
//         const float *values - input values at grid points
//         int n_points - number of points per cell
// bounds: n_points > 0, coeffs is large enough to hold n_points*(n_points+1)/2 floats
// launch: at least one thread per point in the cell

extern "C" __global__ void kernel_entry(float *coeffs, const float *values, int n_points) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_points) {
        float x = idx / static_cast<float>(n_points - 1);
        float y = values[idx];
        
        for (int i = 0; i <= n_points; ++i) {
            coeffs[idx + i * n_points] = y; // out-of-bounds read: coeffs[idx + (n_points+1) * n_points]
        }
    }
}
