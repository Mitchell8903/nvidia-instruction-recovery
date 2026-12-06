// task: Compute the Jaccard index between two sparse MS/MS spectra (int, float, intersection/union)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   spec1: array of masses (int), spec2: array of masses (int), size: number of elements in each spectrum, intersection: output intersection array (float), union_out: output union array (float)
// bounds: size > 0, both spectra are sorted
// launch: gridSize = ceil(size / blockDim.x)

extern "C" __global__ void kernel_entry(const int* spec1, const int* spec2, int size, float* intersection, float* union_out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(size)) {
        return;
    }

    intersection[idx] = 0.0f;
    // Removed __syncthreads()
    union_out[idx] = 0.0f;

    __syncthreads();
}
