// task: Perform cross-checking on feature matches (float descriptor indices).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_indices1 - array of first set of descriptor indices
//        d_indices2 - array of second set of descriptor indices
//        d_matches  - output array for matches
// bounds: d_indices1 and d_indices2 have the same length
// launch: (N, 1) where N is the number of descriptors

__device__ bool areEqual(int a, int b) {
    return a == b;
}

extern "C" __global__ void kernel_entry(const float* d_indices1, const float* d_indices2, int* d_matches) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < gridDim.x * blockDim.x) {
        d_matches[idx] = areEqual(d_indices1[idx], d_indices2[idx]);
    }
}
