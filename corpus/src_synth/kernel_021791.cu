// task: Calculate Euclidean distance between particle and global best for float.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   particles: array of particles, each with 3 floats (x, y, z)
//         global_best: pointer to the global best position (3 floats)
// bounds: grid and block sizes must be such that each thread processes a single particle
// launch: N threads in total, where N is the number of particles

extern "C" __global__ void kernel_entry(float* particles, float* global_best) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) return; // Early exit for out-of-bounds indices
    
    __shared__ float local_particle[3];
    __shared__ float local_global_best[3];
    
    local_particle[threadIdx.x] = particles[idx];
    __syncthreads();
    
    // Removed __syncthreads() to introduce the WAR race
    local_global_best[threadIdx.x] = global_best[idx % 3]; // Assuming global_best is repeated for simplicity
    
    float dx = local_particle[threadIdx.x * 3 + 0] - local_global_best[0];
    float dy = local_particle[threadIdx.x * 3 + 1] - local_global_best[1];
    float dz = local_particle[threadIdx.x * 3 + 2] - local_global_best[2];
    
    float distance = sqrt(dx * dx + dy * dy + dz * dz);
    
    // Output the result (assuming a buffer for results is provided)
    extern __shared__ float shared_result[];
    shared_result[threadIdx.x] = distance;
    __syncthreads();
    
    // Copy the result to global memory if needed
}
