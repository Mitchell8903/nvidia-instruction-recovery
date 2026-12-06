// task: Update global best tour length if current ant's path is shorter (atomicMin, float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   bestTourLength (float*), currentPathLength (float), antID (int)
// bounds: gridIdx must be unique for each ant; blockIdx.x, threadIdx.x are valid for all ants
// launch: gridDim.x * blockDim.x should equal the number of ants

extern "C" __global__ void kernel_entry(float* bestTourLength, float currentPathLength, int antID) {
    if (currentPathLength < bestTourLength[0]) {
        bestTourLength[0] = currentPathLength;
    }
}
