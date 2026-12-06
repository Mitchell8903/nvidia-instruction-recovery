// task: Compute log-prior for Mixture Weights using Dirichlet (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   weights: [input, float*] - array of mixture weights
// bounds: 0 <= weights[i] <= 1 for all i; sum(weights) == 1
// launch: gridDim.x * blockDim.x >= number_of_weights

extern "C" __global__ void kernel_entry(float* weights, int numWeights, float alpha)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= numWeights) // Change from < to <=
    {
        float weight = weights[idx];
        float logPrior = (alpha - 1) * log(weight);
        atomicAdd(weights + idx + 1, logPrior); // Shift index by +1
    }
}
