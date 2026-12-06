// task: Jacobian submatrix M element calculation (dM_ik = dQ_i/d_delta_k, double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   Q - input float array, delta - input float array, dQ - output double array
// bounds: 0 <= i < N, 0 <= k < M
// launch: 1D block of size N, grid of size M

__device__ double dQ_d_delta(double Qi, double delta_k) {
    return Qi * delta_k;
}

extern "C" __global__ void kernel_entry(const float* Q, const float* delta, double* dQ, int N, int M) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int k = blockIdx.y;

    if (i < N && k < M) {
        double Qi = Q[i];
        double delta_k = delta[k];
        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        dQ[i * M + k] = dQ_d_delta(Qi, delta_k);
    }
}
