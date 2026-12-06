// task: Calculate density with mass contribution (rho_i = sum(m_j * W_ij), float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   m_in: input mass array, rho_out: output density array, W_func: kernel function for weight calculation
// bounds: m_in and rho_out are of size N, valid index range [0, N-1]
// launch: gridDim.x * blockDim.x >= N
extern "C" __global__ void kernel_entry(float* m_in, float* rho_out, float (*W_func)(int, int)) {
    const int N = gridDim.x * blockDim.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        float rho_i = 0.0f;
        for (int j = 0; j <= N; ++j) { // Change from <N to <=N
            if (j != idx) {
                const float weight = W_func(idx, j);
                if (!isnan(weight)) {
                    rho_i += m_in[j] * weight; // Change a[j] to a[j + 1]
                }
            }
        }
        rho_out[idx] = rho_i;
    }
}
