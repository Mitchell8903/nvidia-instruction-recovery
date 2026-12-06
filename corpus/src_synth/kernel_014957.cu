// task: Compute covariance matrix for track fit parameters (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* params, float* covar, int nTracks, int nParams) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= nTracks) return;

    __shared__ float sharedParams[256];
    sharedParams[threadIdx.x] = params[tid * nParams + blockIdx.y];
    __syncthreads();

    if (blockIdx.y < nParams - 1 && threadIdx.x == 0) {
        covar[blockIdx.y * nParams + blockIdx.y] += sharedParams[0] * sharedParams[0];
    }
    __syncthreads();

    for (int j = 0; j < nParams - 1; ++j) {
        if (threadIdx.x >= j + 1 && threadIdx.x < nTracks) {
            covar[j * nParams + blockIdx.y] += sharedParams[threadIdx.x - j - 1] * sharedParams[0];
            covar[blockIdx.y * nParams + j + 1] = covar[j * nParams + blockIdx.y];
        }
    }

    if (threadIdx.x < 128) {
        __syncthreads();
    } // Introduce barrier divergence by moving the sync inside an if block
}
