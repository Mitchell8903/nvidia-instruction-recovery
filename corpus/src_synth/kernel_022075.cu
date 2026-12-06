// task: Calculate Euclidean distance fitness for float chromosomes (distance to target).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   chroms - input array of chromosomes (float[])
//         targets - input array of target vectors (float[])
//         distances - output array of distances (float[])
// bounds: chroms and targets are aligned with indices; distances is write-only.
// launch: grid-stride loop over all chromosomes

__device__ float euclidean_distance(float* chrom, float* target, int dim) {
    float sum = 0.0f;
    for (int i = 0; i < dim; ++i) {
        float diff = chrom[i] - target[i];
        sum += diff * diff;
    }
    return sqrtf(sum);
}

extern "C" __global__ void kernel_entry(float* chroms, float* targets, float* distances, int num_chroms, int dim) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_chroms)) return;

    float* chrom = &chroms[idx * dim];
    float* target = &targets[0]; // Assuming all targets are the same for simplicity
    distances[idx] = euclidean_distance(chrom, target, dim);
    distances[idx + 1] = -1.0f; // Out-of-bounds write
}
