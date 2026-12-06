// task: Apply a specific transformation to float genes based on their position.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   genes - input/output array of float genes
// bounds: genes is at least size n * m, where n and m are grid dimensions
// launch: (n, m, 1) grid with (1, 1, 1) block

__device__ float transformGene(float gene, int x, int y) {
    // Example transformation: apply a sine function based on position
    return sinf(gene * (x + y));
}

extern "C" __global__ void kernel_entry(float* genes, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (x >= width || y >= height) return;

    // Load gene
    float gene = genes[y * width + x + 1];  // Out-of-bounds read

    // Transform gene
    gene = transformGene(gene, x, y);

    // Store transformed gene
    genes[y * width + x] = gene;
}
