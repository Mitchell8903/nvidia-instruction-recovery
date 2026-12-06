// task: Compute (sp|sd) ERIs using a precomputed Boys function table in constant memory, double.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_eri_table: precomputed Boys function table in constant memory, [nboys][maxl+1]
//        r_ab:      distance between points A and B, float
//        r_bc:      distance between points B and C, float
//        l:         angular momentum index, int (0..3)
// bounds: nboys >= 256, maxl >= 4, l in [0..3]
// launch: blockDim.x = 128, gridDim.x = (nboys + 127) / 128
extern "C" __global__ void kernel_entry(const double* d_eri_table, float r_ab, float r_bc, int l) {
    const int nboys = 256;
    const int maxl = 4;

    __shared__ double s_eri_table[maxl + 1];

    if (threadIdx.x < maxl + 1) {
        s_eri_table[threadIdx.x] = d_eri_table[l * (maxl + 1) + threadIdx.x];
    }
    __syncthreads();

    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx < nboys) {
        double eri = 0.0;
        for (int i = 0; i <= l; ++i) {
            if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
                __syncthreads();
            }
            eri += s_eri_table[i] * exp(-(r_ab + r_bc) * s_eri_table[i]);
        }
        // Store ERI result in some location, e.g., global memory or shared memory
    }
}
