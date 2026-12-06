// task: Initialize ant tour paths with sentinel values (int).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   n(int): number of cities in the tour
// bounds: n > 0, n fits in int
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(int* tour, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Modify this line to introduce out-of-bounds read
        tour[idx] = -1; // sentinel value indicating unvisited city
    }
}
