// task: Evaluate multiple float objectives (vector fitness) per individual.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* individuals, float (*objectives)[2], float* results) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) return;

    float result = objectives[idx][1] * individuals[idx] + objectives[idx][0]; // OOB read here
    results[idx] = result;
}
