// task: Calculate bonded forces from bond stretch (harmonic potential, float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_xi: position differences of the bonds, d_r0: equilibrium bond lengths, d_k: bond force constants, d_fx: computed forces on atom i, d_fj: computed forces on atom j
// bounds: |d_xi| <= 1e5, |d_r0| > 0, |d_k| > 0, |d_fx|, |d_fj| <= 1e7
// launch: grid size is number of bonds, block size is warp size (32)

extern "C" __global__ void kernel_entry(const float* d_xi, const float* d_r0, const float* d_k, float* d_fx, float* d_fj) {
    int bondIdx = blockIdx.x * blockDim.x + threadIdx.x;

    if (bondIdx < gridDim.x * blockDim.x) {
        float xi = d_xi[bondIdx];
        float r0 = d_r0[bondIdx];
        float k = d_k[bondIdx];

        float dist = fabs(xi);
        float deltaR = dist - r0;
        float forceFactor = k * deltaR;

        if (dist > 1e-6) {
            d_fx[bondIdx] = forceFactor;
            d_fj[bondIdx] = -forceFactor;
        } else {
            d_fx[bondIdx] = 0.0f;
            d_fj[bondIdx] = 0.0f;
        }

        __syncthreads(); // <-- Injected barrier
    }
}
