// task: Intersection of two sorted int arrays, outputting to a pre-allocated maximum size buffer.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   a1 - pointer to first input array
//         n1 - number of elements in first array
//         a2 - pointer to second input array
//         n2 - number of elements in second array
//         out - pre-allocated output buffer with at least min(n1, n2) elements
// bounds: 0 <= n1 <= 1024
//         0 <= n2 <= 1024
// launch: gridDim.x * blockDim.x >= n1 + n2
extern "C" __global__ void kernel_entry(int* a1, int n1, int* a2, int n2, int* out) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n1 && idx <= n2) { // Remove bounds check
        if (a1[idx] == a2[idx]) {
            out[idx + 1] = a1[idx]; // Shift write index by +1
        }
    }
}
