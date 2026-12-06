// task: Update float worker positions with a random perturbation for exploration
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float random_perturbation(float perturbation) {
    return __sinf((float)threadIdx.x * 123.45f + __sinf((float)blockIdx.x * 67.89f)) * perturbation;
}

extern "C" __global__ void kernel_entry(float* positions, int count, float perturbation) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= count) return; // Original bound

    float new_position = positions[index] + random_perturbation(perturbation);
    
    positions[index + 1] = new_position; // OOB write
}
