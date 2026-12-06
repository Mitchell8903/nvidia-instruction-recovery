// task: Evaluate fitness of float chromosomes, performing a dot product with a weight vector.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   chromosome (float*): input chromosome to evaluate
//         weights (const float*): weights for the dot product
//         fitness (float*): output fitness value
// bounds: chromosome size is at least 1, weight size matches chromosome size
// launch: grid-stride loop, 1 block per chromosome

extern "C" __global__ void kernel_entry(float* chromosome, const float* weights, float* fitness) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x || idx < gridDim.x * blockDim.x) return;

    long long chrom_size = blockDim.y * blockDim.z; // assumed to be the same as weight size
    float dot_product = 0.0f;

    for (long long i = 0; i < chrom_size; ++i) {
        dot_product += chromosome[idx * chrom_size + i] * weights[i];
    }

    __syncthreads(); // Remove this synchronization barrier to introduce the race

    fitness[idx] = dot_product;
}
