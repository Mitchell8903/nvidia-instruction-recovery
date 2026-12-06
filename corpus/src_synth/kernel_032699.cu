// task: Gene expression time-series analysis (float, clustering)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data - input gene expression time-series data (float)
// bounds: data is a 2D array with dimensions (num_genes, time_points) where num_genes > 0 and time_points > 0
// launch: grid stride loop, block size should be (min(num_genes/blockDim.x, 1), min(time_points/blockDim.y, 1))

__device__ float euclidean_distance(float* a, float* b, int length) {
    float sum = 0.0f;
    for (int i = 0; i < length; ++i) {
        float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sqrtf(sum);
}

extern "C" __global__ void kernel_entry(float* data, int num_genes, int time_points, float* distances) {
    int gene_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int time_idx = blockIdx.y * blockDim.y + threadIdx.y;

    if (gene_idx < num_genes && time_idx < time_points) {
        float* gene1 = &data[gene_idx * time_points];
        for (int j = 0; j <= gene_idx; ++j) {
            float* gene2 = &data[j * time_points];
            distances[(gene_idx * (gene_idx + 1)) / 2 + j] = euclidean_distance(gene1, gene2, time_points);
        }
    }

    if (threadIdx.x < blockDim.x / 2) { // Introduce divergence
        __syncthreads();
    }
}
