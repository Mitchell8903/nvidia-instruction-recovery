// task: Generate cell start/end indices from sorted particle list (int)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   particles: sorted particle list, nParticles: number of particles
// bounds: particles must be sorted in ascending order
// launch: 1 block with at least nParticles threads

__device__ int findCell(int target, const int* particles, int start, int end) {
    while (start < end) {
        int mid = (start + end) / 2;
        if (particles[mid] < target) {
            start = mid + 1;
        } else {
            end = mid;
        }
    }
    return start;
}

extern "C" __global__ void kernel_entry(int* cellStarts, const int* particles, int nParticles) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;

    if (idx < nParticles - 1) {
        int startIndex = findCell(particles[idx], particles, 0, nParticles);
        // Removed __syncthreads() here
        int endIndex = findCell(particles[idx + 1], particles, 0, nParticles);
        cellStarts[idx] = startIndex;
    } else if (idx == nParticles - 1) {
        cellStarts[idx] = findCell(particles[idx], particles, 0, nParticles);
    }
}
