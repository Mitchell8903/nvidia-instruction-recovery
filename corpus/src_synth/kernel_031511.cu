// task: Jacobian submatrix H element calculation (dH_ik = dP_i/d_delta_k, double)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ double compute_dP_i_d_delta_k(double P_i, double delta_k, double h) {
    return (P_i - delta_k) / h;
}

extern "C" __global__ void kernel_entry(
    double* dH,
    const double* dP,
    const double* d_delta,
    int N,
    int M,
    double h
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N * M) {
        int i = idx / M;
        int k = idx % M;

        double P_i = dP[i];
        // Remove this __syncthreads()
        // __syncthreads();

        double delta_k = d_delta[k];

        dH[idx] = compute_dP_i_d_delta_k(P_i, delta_k, h);
    }
}
