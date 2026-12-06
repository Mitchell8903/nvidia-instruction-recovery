// task: Mutate neural network weights (Gaussian, float) for neuroevolution.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_weights, const float* d_gaussian_noise, int weight_count, float mutation_rate) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(weight_count)) return;

    float& weight = d_weights[idx];
    float noise = d_gaussian_noise[idx];

    // Removed __syncthreads()
    weight += mutation_rate * noise; // Race condition here
}
