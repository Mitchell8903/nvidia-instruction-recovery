// task: Evaluate Rosenbrock function fitness for float chromosomes.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *chromosomes, float *fitnesses, int population_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= population_size) return;

    float x = chromosomes[idx * 2];
    float y = chromosomes[idx * 2 + 1];

    fitnesses[idx] = -(__powf(1.0f - x, 2.0f) + 100.0f * __powf(y - __powf(x, 2.0f), 2.0f));
}
