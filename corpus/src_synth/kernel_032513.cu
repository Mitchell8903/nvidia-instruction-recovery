// task: Particle neighbor list update (int, shared memory sorting)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* particles, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Perform neighbor list update logic here
    // Example: Sort particles based on their position

    // Shared memory for sorting
    __shared__ int shared_particles[256];

    // Copy data to shared memory
    shared_particles[threadIdx.x] = particles[idx];
    // Removed __syncthreads()

    // Sort in shared memory (simple bubble sort for demonstration)
    for (int i = 0; i < 256; ++i) {
        if (threadIdx.x + i < n) {
            for (int j = i + 1; j < 256; ++j) {
                if (threadIdx.x + j < n && shared_particles[threadIdx.x + i] > shared_particles[threadIdx.x + j]) {
                    int temp = shared_particles[threadIdx.x + i];
                    shared_particles[threadIdx.x + i] = shared_particles[threadIdx.x + j];
                    shared_particles[threadIdx.x + j] = temp;
                }
            }
        }
    }

    // Copy sorted data back to global memory
    particles[idx] = shared_particles[threadIdx.x];
}
