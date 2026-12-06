// task: Perform parallel search of theoretical spectra against experimental (float, batched dot product)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   tspec: Theoretical spectra to search against (float*), ntspec: Number of theoretical spectra (int), xspec: Experimental spectrum to compare (float*), nxspec: Length of experimental spectrum (int)
// bounds: ntspec > 0, nxspec > 0
// launch: gridDim.x * blockDim.x >= ntspec

__device__ float dotProduct(float* a, float* b, int len) {
    float sum = 0.0f;
    for (int i = 0; i < len; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* tspec, int ntspec, float* xspec, int nxspec, float* results) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < ntspec) {
        float result = dotProduct(tspec + idx * nxspec, xspec, nxspec);
        __syncthreads(); // Remove this line to introduce WAR data race
        results[idx] = result; // Swap read and write operations
    }
}
