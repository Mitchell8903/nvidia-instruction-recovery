// task: Calculate SNP likelihoods for a batch of loci using HMM, `float` precision.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   loci_data: [input] Pointer to locus data array
// bounds: loci_count >= 1, loci_length >= 1
// launch: gridDim.x = ceil(loci_count / blockDim.x)

__device__ float likelihood(const float* loci_data, int index) {
    return loci_data[index];
}

extern "C" __global__ void kernel_entry(float* output, const float* loci_data, int loci_count, int loci_length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < loci_count) {
        float likelihood_sum = 0.0f;
        for (int i = 0; i < loci_length; ++i) {
            likelihood_sum += likelihood(loci_data, idx * loci_length + i);
        }
        output[idx] = likelihood_sum / loci_length;

        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
    }
}
