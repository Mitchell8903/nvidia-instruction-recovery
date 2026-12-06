// task: Update global best tour length if current ant's path is shorter (atomicMin, double).
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ double clamp(double value, double minVal, double maxVal) {
    return fmax(fmin(value, maxVal), minVal);
}

extern "C" __global__ void kernel_entry(double *bestTourLength, const double *currentAntPath, int pathLength) {
    // Initialize the current best tour length with the maximum possible value
    __shared__ double sharedBestTourLength;
    if (threadIdx.x == 0) {
        sharedBestTourLength = *bestTourLength;
    }
    __syncthreads();

    // Calculate the total length of the current ant's path
    double currentPathLength = 0.0;
    for (int i = 0; i < pathLength - 1; ++i) {
        currentPathLength += fabs(currentAntPath[i] - currentAntPath[i + 1]);
    }

    // Clamp the path length to a reasonable range
    currentPathLength = clamp(currentPathLength, 0.0, __DBL_MAX__);

    // Update the shared best tour length if the current path is shorter
    if (currentPathLength < sharedBestTourLength) {
        *bestTourLength = currentPathLength;  // WAW race here: multiple threads may write to the same memory address
    }

    // Synchronize to ensure all threads have written back to global memory
    __syncthreads();
}
