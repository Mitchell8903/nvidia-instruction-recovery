// task: GMM-EM: Evaluate GMM PDF for a single float point against all components
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x: input value to evaluate GMM PDF, mu: array of means, sigma: array of standard deviations, w: array of weights
// bounds: x is a single float, mu and sigma are arrays of length k, w is an array of length k where each element is between 0 and 1 and their sum is 1
// launch: grid-stride loop over the components
extern "C" __global__ void kernel_entry(float* x, float* mu, float* sigma, float* w, int* k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check for input index
    if (idx >= 1) return; // Only one value to evaluate
    
    float pdf = 0.0f;
    long long i;
    
    for (i = 0; i < *k; ++i) {
        // Bounds check for array access
        if (i >= *k) break;
        
        float diff = x[idx] - mu[i];
        float term1 = -diff * diff / (2.0f * sigma[i] * sigma[i]);
        float term2 = 1.0f / (sigma[i] * sqrt(2.0f * M_PI));
        pdf += w[i] * term1 * term2;
    }
    
    // Store result
    x[0] = pdf; // Race condition here: multiple threads may write to x[0] simultaneously without coordination
}
