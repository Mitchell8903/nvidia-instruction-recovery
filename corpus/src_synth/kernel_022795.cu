// task: Initialize gBest position (double) and fitness (double) from a pre-defined array.
// injection_type: safe

#include <cuda_runtime.h>

// args:   gBestPosition - pointer to double in global memory where best position will be stored
//         gFitness    - pointer to double in global memory where best fitness will be stored
// bounds: gBestPosition and gFitness are valid pointers
// launch: grid size 1x1, block size 1x1 with one thread

extern "C" __global__ void kernel_entry(double* gBestPosition, double* gFitness) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        // Pre-defined array containing the best position and fitness
        const double preDefinedBestPosition = 1.5;
        const double preDefinedFitness = 3.2;

        *gBestPosition = preDefinedBestPosition;
        *gFitness = preDefinedFitness;
    }
}
