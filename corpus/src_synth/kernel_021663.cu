// task: Perform arithmetic crossover for float population (C1=aP1+(1-a)P2).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   a - blending factor (float), P1 - pointer to first population (float*), P2 - pointer to second population (float*), R - pointer to result population (float*)
// bounds: a in [0, 1], P1 and P2 have the same size, R has the same size as P1 and P2
// launch: grid-stride loop over all elements of populations

__device__ float clamp(float value) {
    return fminf(fmaxf(value, 0.0f), 1.0f);
}

extern "C" __global__ void kernel_entry(float a, const float* P1, const float* P2, float* R) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < gridDim.x * blockDim.x) {
        R[index] = clamp(a * P1[index] + (1.0f - a) * P2[index + 1]); // OOB read
    }
}
