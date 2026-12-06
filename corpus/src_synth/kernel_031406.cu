// task: Restrict residual from fine to coarse grid using aggregation (double, sparse matrix multiplication)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   residualFine: pointer to fine grid residuals [float]
//         weights:    pointer to sparse weights [float]
//         indices:    pointer to sparse indices [int]
//         coarseGridResiduals: pointer to coarse grid residuals [float]
// bounds: N <= 1024, M <= 1024
// launch: (N+255)/256 * (M+255)/256
extern "C" __global__ void kernel_entry(const float* residualFine, const float* weights, const int* indices, float* coarseGridResiduals) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= 1024 || col >= 1024) return;

    float sum = 0.0f;
    for (int i = indices[row]; i < indices[row + 1]; ++i) {
        sum += weights[i] * residualFine[indices[row]]; // OOB read here
    }
    __syncthreads();

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        coarseGridResiduals[row / 2] = sum;
    }
}
