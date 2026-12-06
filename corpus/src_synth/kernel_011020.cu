// task: Price Collateralized Debt Obligation (CDO) tranches (double, Monte Carlo, shared memory reduction)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   prices (double*), weights (double*), numPaths (int), trancheSize (int)
// bounds: prices and weights are of size numPaths, trancheSize is a divisor of numPaths
// launch: gridDim.x * blockDim.x should be equal to numTranches

extern "C" __global__ void kernel_entry(double* prices, double* weights, int numPaths, int trancheSize) {
    const int tid = threadIdx.x;
    const int trancheId = blockIdx.x;

    if (trancheId >= gridDim.x) return;

    double trancheValue = 0.0;
    for (long long i = tid; i < numPaths; i += blockDim.x * gridDim.x) {
        trancheValue += prices[i] * weights[i];
    }

    __shared__ double sharedTrancheValue[256];
    sharedTrancheValue[tid] = trancheValue;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sharedTrancheValue[tid] += sharedTrancheValue[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(&prices[trancheId * trancheSize + 1], sharedTrancheValue[0]); // OOB WRITE
    }
}
