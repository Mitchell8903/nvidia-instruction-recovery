// task: Compute entropy of a probability distribution vector (sum(-P[i]*log(P[i])))
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* P, float* output, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;
    
    // Ensure P[i] is not zero to avoid log(0) error
    float p_i = P[idx];
    if (p_i == 0.0f) {
        output[idx] = 0.0f;
        return;
    }
    
    // Introduce barrier divergence
    int tid = threadIdx.x;
    if (tid < blockDim.x / 2) { __syncthreads(); }  // Only half the threads sync
    
    // Compute the entropy for the current element
    output[idx] = -p_i * logf(p_i);
}
