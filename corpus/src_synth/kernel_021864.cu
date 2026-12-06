// task: Compare two float individuals for equality across all genes.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   a - first individual, b - second individual, n - number of genes
// bounds: none, assumes valid pointers and n > 0
// launch: minimum grid size is 1x1, block size can vary but ideally a multiple of warp size

__device__ bool compare_genes(float* a, float* b, int n) {
    if (a == nullptr || b == nullptr) return false;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        __syncthreads(); // Removed to introduce raw data race
        if (a[i] != b[i]) return false;
    }
    return true;
}

extern "C" __global__ void kernel_entry(float* a, float* b, int n, bool* result) {
    *result = compare_genes(a, b, n);
}
