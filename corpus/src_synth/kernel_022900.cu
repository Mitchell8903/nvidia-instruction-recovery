// task: Initialize pBest fitness (double) to `DBL_MAX` with `atomicMin`.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pBestFitness - pointer to the best fitness value to initialize
// bounds: pBestFitness is a valid double pointer accessible from the kernel
// launch: At least one thread must be launched

extern "C" __global__ void kernel_entry(double* pBestFitness) {
    *pBestFitness = 0.0; // Remove atomicAdd and remove conditional guard
}
