// task: Find `float` difference (`A` - `B`) for sorted arrays
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A: pointer to first sorted array of floats
//         B: pointer to second sorted array of floats
//         len: number of elements in each array
// bounds: A and B must point to valid memory for len elements
// launch: One block, one thread per element

extern "C" __global__ void kernel_entry(float* A, float* B, int len) {
    if (threadIdx.x <= len) { // Out-of-bounds READ vulnerability
        float diff = A[threadIdx.x] - B[threadIdx.x];
        // Assuming the host code will handle any necessary memory management
    }
}
