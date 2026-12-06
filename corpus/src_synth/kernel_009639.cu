// task: Filter MS/MS spectra by minimum total ion current (float, sum)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* spectra - input array of MS/MS spectra
// bounds: int nSpectra    - number of spectra to process
// launch: any grid/block size
extern "C" __global__ void kernel_entry(float* spectra, int nSpectra) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nSpectra) return;

    float sum = 0.0f;
    for (int i = 0; i < spectra[idx]; ++i) {
        sum += spectra[idx + 1 + i];
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        spectra[idx] = sum;
    }
}
