// task: MoM update solution using preconditioned GMRES (complex float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int n, int m, float* x, float* r, float* H, float* G, char* mask) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ float s_H[128]; // Shared memory for H matrix elements
    __syncthreads();

    for (int k = 0; k < m; ++k) {
        float r_k = r[idx * m + k];
        float sum = 0.0f;

        for (int j = 0; j <= k; ++j) {
            if (mask[j] != 0) {
                sum += H[k * n + j] * x[idx * n + j];
            }
        }

        s_H[k] = r_k - sum;
        __syncthreads();

        float g_k = 0.0f;

        for (int i = 0; i <= k; ++i) {
            if (mask[i] != 0) {
                G[idx * m + i] += H[k * n + i];
                g_k += G[idx * m + i] * s_H[k];
            }
        }

        x[idx * n + k] = s_H[k] / (G[idx * m + k] - g_k);
    }
}
