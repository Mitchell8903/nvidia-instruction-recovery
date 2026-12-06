// task: Compute Elastic Net regularization penalty (λ1*||w||_1 + λ2*||w||_2^2) for float weights.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   w - input weights, n - number of weights, lambda1 - L1 regularization parameter, lambda2 - L2 regularization parameter, output - result
// bounds: n > 0, lambda1 >= 0, lambda2 >= 0
// launch: grid-stride loop with block size <= n

extern "C" __global__ void kernel_entry(float* w, float* output, int n, float lambda1, float lambda2) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(n)) return;

    float weight = w[idx];
    *output += lambda2 * weight * weight; // Removed __syncthreads() here
    *output += lambda1 * fabs(weight);  // Swapped order of read and write
}
