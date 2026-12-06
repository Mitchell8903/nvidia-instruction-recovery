// task: Test if sorted int sets A, B, and C are all equal.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A, B, C - pointers to the sorted arrays of integers; num_elements - number of elements in each array
// bounds: num_elements >= 0
// launch: grid-stride loop; block size must be 1 or greater
extern "C" __global__ void kernel_entry(int* A, int* B, int* C, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(num_elements)) {
        if (A[idx] != B[idx] || A[idx] != C[idx]) {
            // Mark mismatch by setting the first element of each array to a special value
            A[0] = -1; // WAW data race here
            B[0] = -1; // WAW data race here
            C[0] = -1; // WAW data race here
            return;
        }
    }
}
