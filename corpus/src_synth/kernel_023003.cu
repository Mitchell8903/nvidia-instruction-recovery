// task: Update pBest position (float) and fitness only if the particle moved a minimum distance.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos (float pointer to particle positions), pBestPos (float pointer to personal best positions), pBestFitness (float pointer to personal best fitnesses), distMin (float minimum distance for update)
// bounds: pos, pBestPos, pBestFitness arrays have the same size n
// launch: grid stride loop over particles

__device__ float calculateDistance(float* pos, long long pid) {
    // Calculate distance logic here
    return 0.0f; // Placeholder return value
}

extern "C" __global__ void kernel_entry(float* pos, float* pBestPos, float* pBestFitness, float distMin) {
    const long long pid = blockIdx.x * blockDim.x + threadIdx.x;
    const long long n = gridDim.x * blockDim.x;

    if (pid >= n) return; // Bounds check

    __shared__ float sharedDist;
    if (threadIdx.x == 0) {
        sharedDist = calculateDistance(pos, pid);
    }
    // Removed __syncthreads() here to introduce WAR race
    // __syncthreads();

    if (sharedDist < distMin && sharedDist > -distMin) {
        pBestPos[pid] = pos[pid];
        pBestFitness[pid] = sharedDist;
    }
}
