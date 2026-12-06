// task: Calculate the average mass error for all identified PSMs (double, batched average)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   psmMasses - double pointer to array of PSM masses
// bounds: psmMasses is a valid pointer with a non-zero size
// launch: gridDim.x * blockDim.x must be greater than or equal to the number of PSMs

extern "C" __global__ void kernel_entry(double* psmMasses, double* avgMassError, int numPSMs) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (globalIdx >= numPSMs) {
        return;
    }
    
    // Example calculation: assume the average mass error is simply the sum of all PSM masses
    __shared__ double sharedSum[256];
    int tid = threadIdx.x;
    sharedSum[tid] = psmMasses[globalIdx];
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sharedSum[tid] += sharedSum[tid + s];
        }
        __syncthreads();
    }
    
    // Removed the syncthreads here
    if (tid == 0) {
        atomicAdd(avgMassError, sharedSum[0]);
    }
}
