// task: Affinity Prop: Update responsibility `r` matrix using `double` precision
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   r (output responsibility matrix), m (input message matrix), s (input similarity matrix)
// bounds: n x n matrices for r, m, and s; 0 <= i, j < n
// launch: gridDim.x * blockDim.x >= n

__device__ double compute_responsibility(double a, double b) {
    return fmin(a, b);
}

extern "C" __global__ void kernel_entry(double* r, const double* m, const double* s, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    for (int j = 0; j < n; ++j) {
        if (i == j) continue;

        __shared__ double m_sh[1];
        __shared__ double s_sh[1];

        int sm_j = blockIdx.y * blockDim.x + threadIdx.x;
        while (sm_j < n) {
            if (sm_j == i || sm_j == j) {
                m_sh[0] = m[i * n + sm_j];
                r[i * n + j] = compute_responsibility(r[i * n + j], m_sh[0] * s[j * n + sm_j]); // Injected WAR
                __syncthreads();
                s_sh[0] = s[i * n + sm_j];
            }
            sm_j += blockDim.x;
        }
    }
}
