// task: Genetic variant effect prediction (float, functional scoring)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* variants, float* scores, int n_variants) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Example operation: simple linear scoring with out-of-bounds read
    scores[idx] = variants[idx + 1] * 1.5f + 0.2f; // OOB READ here
}
