// task: General: Compute KL divergence between two float probability distributions
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   p1: Pointer to first distribution (float)
//         p2: Pointer to second distribution (float)
//         n:  Number of elements in the distributions (int)
// bounds: p1 and p2 must point to valid memory locations for n elements
// launch: Can handle varying grid/block sizes, but n must be within int range

extern "C" __global__ void kernel_entry(float *p1, float *p2, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) return;

    __shared__ float shared_p1[256];
    __shared__ float shared_p2[256];

    shared_p1[threadIdx.x] = p1[idx];
    shared_p2[threadIdx.x] = p2[idx];

    if (threadIdx.x == 0) {
        __syncthreads(); // Introduce barrier divergence
    }

    if (shared_p1[threadIdx.x] <= 0 || shared_p2[threadIdx.x] <= 0) {
        return;
    }

    float log_ratio = log(shared_p1[threadIdx.x] / shared_p2[threadIdx.x]);
    float divergence = shared_p1[threadIdx.x] * log_ratio;

    __syncthreads();

    if (threadIdx.x == 0) {
        atomicAdd(&p1[0], divergence);
    }
}
