// task: Evaluate Lennard-Jones parameters from C6 and C12 coefficients (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   r - distance between particles (float)
// bounds: none
// launch: varies, but grid-stride loop should cover all distances
__device__ float evaluate_lennard_jones(float C6, float C12, float r) {
    float r6 = r * r * r * r * r * r;
    return C6 / r6 - C12 / (r6 * r6);
}

extern "C" __global__ void kernel_entry(float* C6s, float* C12s, float* rs, float* results) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < *rs) {  // Injected divergence: condition depends on threadIdx.x
        results[index] = evaluate_lennard_jones(C6s[index], C12s[index], rs[index]);
        __syncthreads();  // Barrier inside the divergent branch
    }
}
