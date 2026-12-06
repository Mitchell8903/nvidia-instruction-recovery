// task: Evaluate particle identification probabilities (float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

extern "C" __global__ void kernel_entry(float *probabilities, const float *features, int num_particles, int feature_dim) {
    long long particle_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (particle_id >= num_particles) {
        return;
    }
    
    float score = 0.0f;
    for (int i = 0; i <= feature_dim; ++i) { // oob_read vulnerability
        score += features[particle_id * feature_dim + i] * features[particle_id * feature_dim + i];
    }
    
    probabilities[particle_id] = sigmoid(score);
}
