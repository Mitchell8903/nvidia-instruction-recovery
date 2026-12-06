// task: Update float particle velocity (V=wV + c1r1(pBest-X) + c2r2(gBest-X))
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ void update_velocity(float* V, const float* w, const float* r1, const float* r2,
                                const float* pBest, const float* gBest, const float* X,
                                int i, int dim) {
    for (int d = 0; d < dim; ++d) {
        V[i * dim + d] = w[i] * V[i * dim + d] +
                         r1[i] * (pBest[i * dim + d] - X[i * dim + d]) +
                         r2[i] * (gBest[i * dim + d] - X[i * dim + d]);
    }
}

extern "C" __global__ void kernel_entry(float* V, const float* w, const float* r1,
                                        const float* r2, const float* pBest,
                                        const float* gBest, const float* X,
                                        int numParticles, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numParticles) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
        update_velocity(V, w, r1, r2, pBest, gBest, X, i, dim);
    }
}
