// task: Calculate the maximum local time step allowed by diffusion (float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float max_dt(float diff_coeff, float dx2) {
    return 0.5f * diff_coeff / dx2;
}

extern "C" __global__ void kernel_entry(float* dt, const float* diff_coeff, float dx2, int N, int M) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N * M) {
        int row = idx / M;
        int col = idx % M;

        // Boundary conditions
        if (row == 0 || row == N - 1 || col == 0 || col == M - 1) {
            dt[idx] = 0.0f; // Zero time step for boundary points
        } else {
            dt[idx] = max_dt(diff_coeff[idx + 1], dx2); // Out-of-bounds read here
        }
    }
}
