// task: Power system security assessment risk calculation (probability * impact, double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   prob: probability of an event occurring (double), impact: impact of the event on the power system (double)
// bounds: prob and impact are non-negative
// launch: grid-stride loop, no shared memory

extern "C" __global__ void kernel_entry(double* prob, double* impact, double* result) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    int numElements = gridDim.x * blockDim.x;

    if (globalIdx >= numElements) return;

    double p = prob[globalIdx];
    double i = impact[globalIdx];

    if (p < 0.0 || p > 1.0 || i < 0.0) {
        result[globalIdx] = -1.0; // Error indicator
    } else {
        result[globalIdx] = p * i;
    }

    __syncthreads();
}
