// task: Evaluate exchange-correlation energy functional (LDA, float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   psis: input wavefunctions (float), npsis: number of wavefunctions, r2s: squared distances between wavefunctions (float), nrs: number of pairs, result: output energy sum (float)
// bounds: psis and r2s must be large enough to accommodate all elements as specified
// launch: grid size and block size can vary; ensure sufficient shared memory per block

__device__ float lda_energy(float psi, float r2) {
    const float alpha = 0.5f;
    const float beta = -0.374f;
    return (alpha * log1pf(psi / r2) + beta * sqrtf(r2)) * psi;
}

extern "C" __global__ void kernel_entry(float* psis, int npsis, float* r2s, int nrs, float* result) {
    __shared__ float shared_r2[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < nrs) {
        shared_r2[tid] = r2s[i];
    }
    __syncthreads();

    float sum = 0.0f;
    for (int j = 0; j < npsis; ++j) {
        int idx = i * npsis + j;
        if (idx >= nrs * npsis) break;

        // Inject WAW data race
        shared_r2[0] = lda_energy(psis[idx], shared_r2[tid % blockDim.x]);
    }
    __syncthreads();

    float local_sum = 0.0f;
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            local_sum += sum + stride;
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(result, local_sum);
    }
}
