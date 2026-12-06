// task: Solve 2x2 linear system (Av=b) for flow (half)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - pointer to the matrix [4 floats], b - pointer to the vector [2 floats]
// bounds: A is a 2x2 matrix, b is a 2-element vector
// launch: gridDim.x * blockDim.x >= 1

extern "C" __global__ void kernel_entry(float* A, float* b) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0) {
        // Solve the system Ax = b for x
        float det = A[0] * A[3] - A[1] * A[2];
        if (det != 0.0f) {
            float inv_det = 1.0f / det;
            float x0 = (b[0] * A[3] - b[1] * A[2]) * inv_det;
            float x1 = (-b[0] * A[1] + b[1] * A[0]) * inv_det;
            // Write the solution back to the vector
            __syncthreads();  // Add a synchronization barrier here
            b[0] = x0;
            b[1] = x1;
        }
    }
}
