// task: GMM-EM: Update Cholesky decomposition of covariance matrices (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   covs: pointer to array of covariance matrices
//         chol: pointer to array of Cholesky decompositions
//         n: number of covariance matrices
// bounds: 0 <= i < n
// launch: threads_per_block = 1; grid_size = n

extern "C" __global__ void kernel_entry(float* covs, float* chol, int n) {
    int idx = blockIdx.x;

    if (idx >= n) return;

    float c00 = covs[idx * 9 + 0];
    float c10 = covs[idx * 9 + 1];
    float c11 = covs[idx * 9 + 4];
    float c20 = covs[idx * 9 + 6];
    float c21 = covs[idx * 9 + 7];
    float c22 = covs[idx * 9 + 8];

    __shared__ float shared_c[3];

    shared_c[0] = c00;
    shared_c[1] = c11 - c10 * c10 / c00;
    shared_c[2] = (c21 - c20 * c10 / c00) / sqrtf(shared_c[1]);

    __syncthreads();

    chol[idx * 9 + 0] = c00;
    chol[idx * 9 + 4] = c11;
    chol[idx * 9 + 8] = c22;

    if (idx == 0) {
        chol[0] = sqrtf(c00);
        chol[5] = sqrtf(shared_c[1]);
        chol[10] = shared_c[2];
    }
}
