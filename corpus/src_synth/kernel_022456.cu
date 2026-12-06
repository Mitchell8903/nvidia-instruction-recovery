// task: Fused calculation of desirability, sum, and cumulative probabilities (float).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* desires,
    const float* weights,
    float* sums,
    float* cumul_probs,
    int num_items,
    int batch_size) {
    
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(batch_size)) return;
    
    __shared__ float shared_desires[256];
    __shared__ float shared_weights[256];
    
    shared_desires[threadIdx.x] = desires[idx * num_items + threadIdx.x];
    shared_weights[threadIdx.x] = weights[idx * num_items + threadIdx.x];
    __syncthreads();
    
    float sum = 0.0f;
    for (int i = threadIdx.x; i < num_items; i += blockDim.x) {
        sum += shared_desires[i] * shared_weights[i];
    }
    __syncthreads();
    
    int tid = threadIdx.x;
    while (tid + 128 < blockDim.x) {
        shared_desires[tid] += shared_desires[tid + 128];
        __syncthreads();
        tid <<= 1;
    }
    if (tid < 64) {
        shared_desires[tid] += shared_desires[tid + 32];
        shared_desires[tid] += shared_desires[tid + 16];
        shared_desires[tid] += shared_desires[tid + 8];
        shared_desires[tid] += shared_desires[tid + 4];
        shared_desires[tid] += shared_desires[tid + 2];
        shared_desires[tid] += shared_desires[tid + 1];
    }
    __syncthreads();
    
    if (threadIdx.x == 0) {
        sums[idx] = shared_desires[0];
        float cumul_prob = 1.0f;
        for (int i = 0; i < num_items; ++i) {
            cumul_prob *= 1.0f - exp(-shared_weights[i] * shared_desires[i]);
            cumul_probs[idx * num_items + i] = cumul_prob; // Out-of-bounds write here
        }
    }
}
