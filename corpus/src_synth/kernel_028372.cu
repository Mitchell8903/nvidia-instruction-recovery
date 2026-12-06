// task: Fused MFCC, Delta, and Delta-Delta computation for 20 half coefficients
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input half MFCC coefficients, out: output MFCC with Delta and Delta-Delta, nCoeffs: number of coefficients
// bounds: 0 <= i < nCoeffs
// launch: min(128, nCoeffs) threads per block, ceil(nCoeffs / blockDim.x) blocks
extern "C" __global__ void kernel_entry(float* in, float* out, int nCoeffs) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= nCoeffs) return;

    // Calculate Delta coefficients
    float delta1 = 0.0f;
    if (idx > 0) delta1 = in[idx] - in[idx - 1];
    __syncthreads(); // Add a synchronization barrier here to fix the race
    out[nCoeffs + idx] = delta1;

    // Calculate Delta-Delta coefficients
    float delta2 = 0.0f;
    if (idx > 1) delta2 = delta1 - (in[idx - 1] - in[idx - 2]);
    __syncthreads(); // Add a synchronization barrier here to fix the race
    out[2 * nCoeffs + idx] = delta2;
}
