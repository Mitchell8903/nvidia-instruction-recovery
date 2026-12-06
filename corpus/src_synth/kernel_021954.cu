// task: Update the diversity metric for a float population.
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* pop - input population array of size N
// bounds: 0 <= i < N
// launch: grid-stride loop; N is multiple of blockDim.x

__device__ float distance(float a, float b) {
    return fabsf(a - b);
}

extern "C" __global__ void kernel_entry(float* pop) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int N = gridDim.x * blockDim.x;

    if (idx >= N) {
        return;
    }

    float sum = 0.0f;
    for (int i = 0; i < N; ++i) {
        sum += distance(pop[idx], pop[i]);
    }
    pop[idx] = sum / N;
}
