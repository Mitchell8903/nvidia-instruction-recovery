// task: Evaluate Sphere function (sum of squares) fitness for float chromosomes.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   chromosome: pointer to float chromosome, size: number of elements in chromosome
// bounds: size > 0
// launch: 1 block, gridStride is size

__device__ float sphere(const float* chromosome, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += chromosome[i] * chromosome[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* fitness, const float* chromosomes, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Removed the if (idx < size) guard to introduce a WAW race
    fitness[idx] = sphere(&chromosomes[idx * size], size);
}
