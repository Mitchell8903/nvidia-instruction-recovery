// task: Apply simulated binary crossover (SBX) for half precision genotypes.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   geno1: input genotype 1, geno2: input genotype 2, offspring: output offspring, alpha: crossover parameter, eta: distribution index
// bounds: geno1 and geno2 must be of the same length and within [0.0f, 1.0f], offspring has the same length as inputs
// launch: grid-stride loop over genotype elements

__device__ float simulated_binary_crossover(float x1, float x2, float alpha, float eta) {
    if (x1 < x2) return ((pow((alpha + 1.0f) / 2.0f, 1.0f / (eta + 1.0f)) * (2.0f * x1 - x2) + (x2 - x1) * (1.0f - pow(2.0f * alpha - 1.0f, eta + 1.0f))) / 2.0f);
    else       return ((pow((alpha + 1.0f) / 2.0f, 1.0f / (eta + 1.0f)) * (2.0f * x2 - x1) + (x1 - x2) * (1.0f - pow(2.0f * alpha - 1.0f, eta + 1.0f))) / 2.0f);
}

extern "C" __global__ void kernel_entry(float* geno1, float* geno2, float* offspring, int len, float alpha, float eta) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;

    offspring[idx] = simulated_binary_crossover(geno1[idx], geno2[idx], alpha, eta); // Removed __syncthreads()
}
