// task: Jacobi rotation application for Eigenvalue problems (2x2 submatrix) float
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x - input matrix elements, y - output matrix elements, c - cosine, s - sine
// bounds: x[0], x[1], x[2], x[3] must be initialized; x[1] and x[2] are accessed as sub-matrix [x[1], x[2]; x[2], x[3]]
// launch: (1, 1) grid size with block size that fits the matrix dimensions
extern "C" __global__ void kernel_entry(float* x, float* y, float c, float s) {
    // Perform Jacobi rotation on a 2x2 submatrix [x[1], x[2]; x[2], x[3]]
    int idx = threadIdx.x;
    
    if (idx == 0) {
        y[1] = x[1] * c - x[2] * s; // Race here: reads y[1] before write to y[1]
        y[2] = x[1] * s + x[2] * c;
        y[3] = x[3];
    } else if (idx == 1) {
        __syncthreads(); // Remove this barrier
        y[0] = x[0];
        y[1] = x[1];
        y[2] = x[2];
        y[3] = x[3];
    }
}
