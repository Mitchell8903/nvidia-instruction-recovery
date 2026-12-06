// task: Active power flow sensitivity calculation (dP_ij/d_delta_k, double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   p_ij: input power matrix of size n*n
//         delta_k: angle vector of size n
//         dP_ij_d_delta_k: output sensitivity matrix of size n*n
// bounds: n > 0, all elements in p_ij and delta_k are finite
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(double* p_ij, double* delta_k, double* dP_ij_d_delta_k, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        for (int j = 0; j < n; ++j) {
            __shared__ double s_p_ij_j;
            if (threadIdx.x == 0) {
                s_p_ij_j = p_ij[j];
            }
            // Remove the syncthreads() here

            if (threadIdx.x == idx % blockDim.x) {
                dP_ij_d_delta_k[idx * n + j] = s_p_ij_j * sin(delta_k[idx]);
            }
        }
    }
}
