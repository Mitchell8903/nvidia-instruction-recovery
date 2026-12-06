// task: Compute a component of the CCSD T2 amplitude update (e.g., P(ij)P(ab) <ij|ab> + ...), double.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   i, j, k, l, m, n, a, b, c, d, p, q, r, s - indices
// bounds: 0 <= i,j,k,l,m,n,a,b,c,d,p,q,r,s < N
// launch: grid-stride loop over (i, j)
extern "C" __global__ void kernel_entry(int* pPij, int* pPaq, double* pVijkl, long long N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= N || j >= N) return;

    double sum = 0.0;
    for (int k = 0; k < N; ++k) {
        for (int l = 0; l < N; ++l) {
            long long ijkl = i * N * N * N + j * N * N + k * N + l;
            sum += pPij[i * N + j] * pPaq[k * N + l] * pVijkl[ijkl];
        }
    }

    // Store result in shared memory if needed, otherwise use global memory
    extern __shared__ double s_shared[];
    int tid = threadIdx.x;
    s_shared[tid] = sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_shared[tid] += s_shared[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        // Inject WAW data race by replacing atomicAdd with a plain non-atomic write
        pPij[i * N + j] = s_shared[0];
    }
}
