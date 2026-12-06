// task: Evaluate fitness (float) for particles and perform a validity check on positions.
// injection_type: safe

#include <cuda_runtime.h>

// args:   float *fitness - output array for fitness values
//         char *positions - input array of particle positions
//         int *validity - output array for validity flags
// bounds: N >= 1, positions and validity have space for at least N elements
// launch: gridDim.x * blockDim.x >= N

__device__ float evaluate_fitness(float x) {
    return x * x + x + 2.0f;
}

extern "C" __global__ void kernel_entry(float *fitness, char *positions, int *validity, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        float pos = positions[idx];
        if (pos >= -1.0f && pos <= 1.0f) {
            validity[idx] = 1;
            fitness[idx] = evaluate_fitness(pos);
        } else {
            validity[idx] = 0;
            fitness[idx] = 0.0f;
        }
    }
}
