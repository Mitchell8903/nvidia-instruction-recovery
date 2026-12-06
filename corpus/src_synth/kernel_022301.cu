// task: Apply targeted mutation to int chromosomes based on their contribution to fitness.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   chroms: input chromosomes as int arrays
// bounds: chroms has width * height elements
// launch: (width * height) / blockDim.x threads per block

extern "C" __global__ void kernel_entry(int* chroms, float* fitnesses, int* mutations, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width * height) return;

    // Bounds check
    if (x < 0 || x >= width * height) return;

    int chrom = chroms[x];
    float fitness = fitnesses[x];

    // Targeted mutation based on fitness contribution
    if (fitness > 0.5f) {
        mutations[x] = chrom + 1;
    } else if (fitness < -0.5f) {
        mutations[x] = chrom - 1;
    } else {
        mutations[x] = chrom;
    }
}
