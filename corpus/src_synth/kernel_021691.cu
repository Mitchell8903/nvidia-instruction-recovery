// task: Apply one-point crossover for int population using `__ldg` for parent indices.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* offspring, const int* parent1, const int* parent2, int population_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(population_size)) return;

    // Apply one-point crossover
    int point = __ldg(&parent1[idx]);
    if (point < 0 || point >= static_cast<int>(sizeof(int) * 8)) return; // Bounds check for point

    int mask = (1LL << point) - 1;
    offspring[idx + 1] = (__ldg(&parent1[idx]) & mask) | (__ldg(&parent2[idx]) & ~mask); // Out-of-bounds write
}
