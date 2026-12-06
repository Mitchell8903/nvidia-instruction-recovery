// task: Perform DE/best/1 mutation for double population (donor vector creation).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pop - input population of doubles
//        donor - output donor vector
//        bounds - lower and upper bounds as a pair of doubles
// bounds: 0 <= bounds[0] < bounds[1]
// launch: N threads per block, multiple blocks

__device__ double clamp(double value, double low, double high) {
    return fmax(low, fmin(value, high));
}

extern "C" __global__ void kernel_entry(double* pop, double* donor, const double* bounds, int popSize) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < popSize) {
        int r1 = idx ^ 0x5f37594a; // Randomly chosen multiplier for XOR
        int r2 = idx ^ 0x7b977b97;
        int r3 = idx ^ 0xf2dadaad;

        double* parent = &pop[idx * popSize];
        double* parentPrime = &pop[r1 % popSize * popSize];
        double* parentPrimePrime = &pop[r2 % popSize * popSize];

        for (int i = 0; i < popSize; ++i) {
            donor[i] = clamp(parent[i] + bounds[1] - parentPrime[i], bounds[0], bounds[1]);
            donor[i + popSize] = clamp(parent[i] + bounds[1] - parentPrimePrime[i], bounds[0], bounds[1]);
        }
    }
}
