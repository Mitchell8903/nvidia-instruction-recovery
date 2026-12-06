// task: Apply DE binomial crossover for float population, generating trial vector.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pop: Population of float vectors, trial: Trial vector to fill, p: Probability for crossover, N: Vector length
// bounds: pop and trial are not null, 0 <= p <= 1, N > 0
// launch: grid-stride loop over population elements

__device__ float random_float() {
    return __sinf(threadIdx.x * 27.3f) - 0.5f;
}

extern "C" __global__ void kernel_entry(float* pop, float* trial, float p, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    bool crossover = random_float() < p;
    trial[idx] = crossover ? pop[idx] : pop[N + idx]; // Removed the conditional guard
}
