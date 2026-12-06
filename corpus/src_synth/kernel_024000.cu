// task: Newton's method for system of N float equations, using shared memory for function evaluations
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   N - number of equations, x - input/output vector, tol - tolerance for convergence
// bounds: N > 0, x is sufficiently large to hold N elements, tol > 0
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(int N, float* x, float tol) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    extern __shared__ float f_values[];
    extern __shared__ float df_values[];

    // Function evaluations and derivative values
    f_values[threadIdx.x] = 0.0f;
    df_values[threadIdx.x] = 0.0f;

    // Evaluate function and its derivative
    for (int i = 0; i < N; ++i) {
        float h = 1e-5f;
        float xi = x[idx * N + i];
        float xi_plus_h = xi + h;
        float xi_minus_h = xi - h;

        f_values[threadIdx.x] += (xi_plus_h * xi_plus_h * xi_plus_h - xi * xi * xi) / (3.0f * h);
        df_values[threadIdx.x] += (3.0f * xi_plus_h * xi_plus_h - 3.0f * xi) / (2.0f * h);
    }

    __syncthreads();

    // Newton's method update
    float f_x = 0.0f;
    float df_x = 0.0f;
    for (int i = 0; i < N; ++i) {
        f_x += f_values[i];
        df_x += df_values[i];
    }

    if (df_x != 0.0f) {
        x[idx * N + 1] -= f_x / df_x; // Out-of-bounds read here
    }
}
