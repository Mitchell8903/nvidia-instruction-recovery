// task: Compute total pheromone delta for MMAS best path update (double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_pheroDelta: [output] double array to store pheromone deltas, nPaths: number of paths, pathLengths: length of each path, step: current iteration step
// bounds: nPaths > 0, pathLengths[i] > 0 for all i, step >= 0
// launch: grid stride loop, uniform block size

__device__ double pheromoneDelta(double phero, int step) {
    return phero * (1.0 - 0.5 * step);
}

extern "C" __global__ void kernel_entry(double* d_pheroDelta, const int* pathLengths, int nPaths, int step) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nPaths) {
        int pathLength = pathLengths[idx];
        double phero = 0.0;
        for (int i = 0; i < pathLength; ++i) {
            // Bounds check for global memory access
            // Assuming shared memory is not used here and bounds are checked before launch
            phero += d_pheroDelta[idx * pathLength + i];
        }
        // Remove __syncthreads() to introduce raw data race
        // __syncthreads();
        // Calculate pheromone delta for the current path
        double delta = pheromoneDelta(phero, step);
        // Bounds check for global memory access
        if (idx < nPaths) {
            d_pheroDelta[idx] = delta;
        }
    }
}
