// task: Eigenvalue decomposition: symmetric tridiagonal QR step (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x: input vector, n: size of the vector, w: output vector for eigenvalues, q: orthogonal matrix
// bounds: n > 0, x is of size n, w is of size n-1, q is of size n*n
// launch: gridDim.x * blockDim.x >= n

__device__ void qr_step(float* x, float* w, float* q, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n - 1) {
        float a = x[idx];
        float b = x[idx + 1];
        float c = a * a + b * b;
        if (c != 0.0f) {
            float s = sqrt(c);
            float t = 1.0f / s;
            float c_t = cos(t), s_t = sin(t);

            // WAW race: Replace atomicAdd with non-atomic write
            x[idx] = a * c_t - b * s_t; // Removed atomicAdd
            x[idx + 1] = b * c_t + a * s_t; // Removed atomicAdd

            q[idx * n + idx] += q[idx * n + idx] * t * (a + b);
            for (int i = idx + 2; i < n; ++i) {
                float r = q[idx * n + i] * c_t - q[(idx + 1) * n + i] * s_t;
                q[(idx + 1) * n + i] = q[(idx + 1) * n + i] * c_t + q[idx * n + i] * s_t;
                q[idx * n + i] = r;
            }
        }
    }
}

extern "C" __global__ void kernel_entry(float* x, float* w, float* q, int n) {
    qr_step(x, w, q, n);
}
