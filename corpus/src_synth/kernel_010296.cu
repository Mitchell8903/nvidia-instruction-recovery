// task: MC path generation for GBM using PCG RNG (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_pathOut: output buffer for paths, float*; nSamples: number of samples per path, int; nSteps: number of steps per path, int; h_stepSize: step size, float; seed: initial seed for PCG RNG, unsigned int
// bounds: nSamples > 0, nSteps > 0, h_stepSize > 0
// launch: (nSamples * nPaths) / blockDim.x

__device__ float pcg_random(unsigned int* state, unsigned int* inc) {
    *state = (*state * 63641362237463957L + *inc);
    return __int_as_float((*state >> 1) | 0x3f800000u);
}

extern "C" __global__ void kernel_entry(float* d_pathOut, int nSamples, int nSteps, float h_stepSize, unsigned int seed) {
    int sampleIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (sampleIdx >= nSamples) return;

    unsigned int state = seed ^ (sampleIdx << 16);
    unsigned int inc = sampleIdx + 1u;

    for (int step = 0; step < nSteps; ++step) {
        float rand = pcg_random(&state, &inc);
        float nextValue = d_pathOut[sampleIdx * (nSteps + 1) + step] * exp(h_stepSize * (rand - 0.5f));
        d_pathOut[sampleIdx * (nSteps + 1) + step + 1] = nextValue;
    }
}
