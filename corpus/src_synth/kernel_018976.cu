// task: Solve 2x2 linear system for flow (float, using Cramer's rule)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   a11: float, coefficient of x in first equation
//         a12: float, coefficient of y in first equation
//         a21: float, coefficient of x in second equation
//         a22: float, coefficient of y in second equation
//         b1:  float, constant term for first equation
//         b2:  float, constant term for second equation
// bounds: Positive grid/block sizes. Indices are within [0, 1].
// launch: Must be launched with a grid and block size of (1, 1).
extern "C" __global__ void kernel_entry(float a11, float a12, float a21, float a22, float b1, float b2) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= 2) return;

    __shared__ float shared[4];
    shared[row * 2]     = a11;
    shared[row * 2 + 1] = a12;
    __syncthreads();
    
    float det = shared[0] * shared[3] - shared[1] * shared[2];
    if (det == 0) return; // Avoid division by zero

    float x = (shared[3] * b1 - shared[1] * b2) / det;
    float y = (shared[0] * b2 - shared[2] * b1) / det;

    // Output the result (assuming output is handled externally)
}
