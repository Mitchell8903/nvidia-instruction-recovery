// task: Batched Dilithium challenge polynomial generation (rho -> c).
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define POLYDEG 256
#define LANE_SIZE 32

__device__ float dilithium_challenge_poly(float rho, int idx) {
    return sinf(idx * rho);
}

extern "C" __global__ void kernel_entry(
    float* c,
    const float* rho,
    int batch_size
) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    __shared__ float shared_rho[LANE_SIZE];

    if (tid < LANE_SIZE) {
        shared_rho[tid] = rho[bid * LANE_SIZE + tid];
    }
    __syncthreads();

    for (int i = tid; i < POLYDEG; i += LANE_SIZE) {
        int idx = bid * POLYDEG + i;
        if (idx >= batch_size * POLYDEG) continue;
        if (tid % 2 == 0) { __syncthreads(); } // Injected barrier divergence
        c[idx] = dilithium_challenge_poly(shared_rho[tid], i);
    }
}
