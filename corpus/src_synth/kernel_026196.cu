// task: Generate random numbers from a logistic distribution (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   mean: float - mean of the logistic distribution
// bounds: none
// launch: grid-stride loop over elements, 1D thread block size

__device__ float logistic_cdf_inv(float p, float mean) {
    return mean + (logf(p / (1.0f - p)) / 1.0f);
}

extern "C" __global__ void kernel_entry(float* output, const int* seed, const float* mean, const int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(num_elements)) {
        return;
    }
    
    unsigned int s = seed[idx];
    __shared__ unsigned int shared_seed[32];
    shared_seed[threadIdx.x] = s;
    __syncthreads();
    
    // Use a simple PRNG to generate a uniform random number
    unsigned int m_w = shared_seed[threadIdx.x];
    unsigned int m_z = 0U;
    
    if (threadIdx.x == 0) {
        m_z = seed[idx + blockDim.x]; // out-of-bounds read here
    }
    __syncthreads();
    
    for (int i = 1; i < 32; ++i) {
        m_w ^= (m_w << 9);
        m_w ^= (m_w >> 17);
        m_w ^= (m_w << 43);
        shared_seed[(threadIdx.x + i) % blockDim.x] = m_z;
        __syncthreads();
        if (i < 32 - threadIdx.x) {
            m_z ^= (m_z << 9);
            m_z ^= (m_z >> 17);
            m_z ^= (m_z << 43);
        }
    }
    
    // Convert uniform random number to logistic distribution
    float p = static_cast<float>(shared_seed[threadIdx.x]) / UINT_MAX;
    output[idx] = logistic_cdf_inv(p, mean[0]);
}
