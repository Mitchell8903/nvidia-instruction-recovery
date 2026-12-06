// task: FDM pricing with Crank-Nicolson scheme (tridiagonal solver step excluded) (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   S[] - input array of stock prices, N - size of array
// bounds: 0 <= i < N
// launch: 1D grid with N blocks and 1 thread per block

extern "C" __global__ void kernel_entry(float* S, int N) {
    int i = blockIdx.x;
    if (i >= N) return;

    float a = -0.5f * 0.02f; // diffusion coefficient
    float b = 1.0f + 0.5f * 0.02f; // drift coefficient
    float c = -0.5f * 0.02f; // diffusion coefficient

    __shared__ float S_shared[3];
    S_shared[1] = S[i];

    if (i > 0) {
        S_shared[0] = S[i - 1];
    } else {
        S_shared[0] = 0.0f; // boundary condition
    }

    if (i < N - 1) {
        S_shared[2] = S[i + 1];
    } else {
        S_shared[2] = 0.0f; // boundary condition
    }

    __syncthreads();

    float tmp = a * S_shared[0] + b * S_shared[1] + c * S_shared[2];

    if (i > 0) {
        S[i - 1] = tmp;
    }
}
