// task: Intersection of two unsorted long long arrays, counting common elements.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   a1 - pointer to first array
//         a2 - pointer to second array
//         n1 - size of first array
//         n2 - size of second array
// bounds: both arrays are non-empty
// launch: grid-stride loop over a1, each block processes elements of a2
extern "C" __global__ void kernel_entry(const long long* a1, const long long* a2, int n1, int n2, int* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n1) return;

    bool found = false;
    for (int i = 0; i < n2 && !found; ++i) {
        if (a1[idx] == a2[i]) {
            result[idx] = 1;
            found = true;
        }
    }

    // Injected vulnerability: missing __syncthreads() before the read
}
