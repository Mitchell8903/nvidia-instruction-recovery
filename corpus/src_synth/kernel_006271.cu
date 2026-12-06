// task: Compute acoustic pressure field from source (float, solve wave equation with source term)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   p_out(float*): output pressure field, q_in(float*): input source term
// bounds: N x N grid, valid indices 0 to N-1 for both dimensions
// launch: N * N threads per block

extern "C" __global__ void kernel_entry(float* p_out, float* q_in) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    const int N = gridDim.x * blockDim.x;

    if (i >= N || j >= N) return;

    __shared__ float p_sh[16][16];

    // Initialize shared memory
    int pi = i - 1, pj = j;
    if (pi < 0) pi = 0;
    if (pj < 0) pj = 0;
    p_sh[threadIdx.y][threadIdx.x] = __ldg(p_out + pi * N + pj);

    pi = i + 1; pj = j;
    if (pi >= N) pi = N - 1;
    if (pj < 0) pj = 0;
    p_sh[threadIdx.y + 1][threadIdx.x] = __ldg(p_out + pi * N + pj);

    pi = i; pj = j - 1;
    if (pi < 0) pi = 0;
    if (pj < 0) pj = 0;
    p_sh[threadIdx.y][threadIdx.x + 1] = __ldg(p_out + pi * N + pj);

    pi = i; pj = j + 1;
    if (pi < 0) pi = 0;
    if (pj >= N) pj = N - 1;
    p_sh[threadIdx.y][threadIdx.x + 2] = __ldg(p_out + pi * N + pj);

    __syncthreads();

    // Compute pressure update
    float p_new = 0.0f;
    p_new += p_sh[threadIdx.y - 1][threadIdx.x]; // Out-of-bounds read here
    p_new += p_sh[threadIdx.y + 1][threadIdx.x];
    p_new += p_sh[threadIdx.y][threadIdx.x - 1];
    p_new += p_sh[threadIdx.y][threadIdx.x + 2];

    p_new -= 4.0f * p_sh[threadIdx.y][threadIdx.x];
    p_new *= 0.25f; // Coefficient based on wave equation discretization

    // Add source term
    if (i == j) {
        p_new += q_in[i * N + j];
    }

    __syncthreads();

    // Store result back to global memory
    p_out[i * N + j] = p_new;
}
