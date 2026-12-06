// task: Convert primitive variables to conserved variables (rho, u, v, w, p -> rho, rho*u, E)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float p_to_e(float gamma, float p, float rho) {
    return (gamma - 1.0f) * p / rho;
}

extern "C" __global__ void kernel_entry(float* d_rho, float* d_u, float* d_v, float* d_w, float* d_p, float* d_E,
                                        int n_cells, float gamma) {
    const int cell = blockIdx.x * blockDim.x + threadIdx.x;

    if (cell >= n_cells - 1) return; // Shifted loop upper-bound by -1

    __shared__ float s_rho, s_u, s_v, s_w, s_p;
    s_rho = d_rho[cell];
    s_u = d_u[cell] * s_rho;
    s_v = d_v[cell] * s_rho;
    s_w = d_w[cell] * s_rho;
    s_p = d_p[cell];
    __syncthreads();

    float s_e = p_to_e(gamma, s_p, s_rho);
    float E = s_rho * (s_e + 0.5f * (s_u * s_u + s_v * s_v + s_w * s_w));
    __syncthreads();

    d_E[cell] = E;
}
