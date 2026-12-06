// task: Gene expression noise simulation (float, stochastic ODEs)
// injection_type: safe

#include <cuda_runtime.h>

// args:   x - input/output array of gene expressions (float)
// bounds: N - number of genes
// launch: 1D grid with at least ceil(N/256) blocks, block size 256

__device__ void update_gene_expression(float& x) {
    float noise = __sinf(x * 0.1f); // Simplified stochastic noise
    x += noise;
}

extern "C" __global__ void kernel_entry(float* x, int N) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= N) return;

    __shared__ float s_x[256];
    s_x[threadIdx.x] = x[idx];
    __syncthreads();

    update_gene_expression(s_x[threadIdx.x]);
    __syncthreads();

    x[idx] = s_x[threadIdx.x];
}
