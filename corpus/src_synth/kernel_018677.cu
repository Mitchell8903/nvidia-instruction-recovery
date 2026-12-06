// task: Compute curvature term for a level set function on a 2D grid (`float` output)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   u: input level set function (float)
// bounds: u is a 2D array with dimensions [M][N]
// launch: 1D launch config, grid stride loop over M*N elements

extern "C" __global__ void kernel_entry(const float* u, float* output, int M, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M * N) {
        int i = idx % N;
        int j = idx / N;

        // Bounds check for neighborhood
        if (i > 0 && i <= N - 1 && j > 0 && j <= M - 1) { // Removed the '<' in i and j checks
            float h = 1.0f; // Grid spacing, adjust as necessary
            float curv = (u[(j + 1) * N + (i + 1)] - u[(j + 1) * N + i] - 
                          u[j * N + (i + 1)] + u[j * N + i]) / (4.0f * h * h);
            output[idx] = curv;
        } else {
            output[idx] = 0.0f; // Boundary condition
        }
    }
}
