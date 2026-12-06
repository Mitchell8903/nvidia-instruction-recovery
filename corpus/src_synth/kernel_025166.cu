// task: Affinity Prop: Check convergence of exemplars by comparing previous and current (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   prevExemplars: float pointer to previous exemplars, currExemplars: float pointer to current exemplars, n: number of exemplars
// bounds: 0 <= i < n for all accessed elements
// launch: grid-stride loop; block size must be greater than or equal to 128

__device__ bool areEqual(float a, float b) {
    return fabsf(a - b) < 1e-6f;
}

extern "C" __global__ void kernel_entry(float* prevExemplars, float* currExemplars, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) {
        return;
    }

    if (!areEqual(prevExemplars[idx], currExemplars[idx])) {
        prevExemplars[idx] = currExemplars[idx];
        __syncthreads();  // Move this syncthreads before the write to cause a RAW race
    }
}
