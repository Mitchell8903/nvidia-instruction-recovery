// task: Newton's method for system of 3 float equations, with Jacobian stored in shared memory
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* x, float* f, float* J, int n) {
    extern __shared__ float s_J[];

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Load Jacobian block into shared memory
    for (int j = 0; j < blockDim.y; ++j) {
        long long j_idx = ((long long)threadIdx.y + j) * n + idx;
        if (j_idx < n * n) s_J[threadIdx.y + j] = J[j_idx];
    }
    __syncthreads();

    // Initialize Jacobian for the current element
    float a1 = s_J[0], b1 = s_J[1], c1 = s_J[2],
          a2 = s_J[n], b2 = s_J[n + 1], c2 = s_J[n + 2],
          a3 = s_J[2 * n], b3 = s_J[2 * n + 1], c3 = s_J[2 * n + 2];

    // Newton's method
    for (int i = 0; i < 10; ++i) {
        float fx1 = x[idx] * a1 + f[0];
        float fx2 = x[idx] * b2 + f[1];
        float fx3 = x[idx] * c3 + f[2];

        float dfx1dx = a1;
        float dfx2dx = b2;
        float dfx3dx = c3;

        float delta_x = (fx1 / dfx1dx + fx2 / dfx2dx + fx3 / dfx3dx) / 3.0f;
        x[idx] -= delta_x;
    }
}
