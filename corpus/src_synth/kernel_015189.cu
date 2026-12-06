// task: Restrict `double` conserved variables from AMR child grid to parent grid.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src (input) - double* of conserved variables on child grid
//         dest (output) - double* of conserved variables on parent grid
//         childSize (input) - int, size of the child grid
//         parentSize (input) - int, size of the parent grid
// bounds: src and dest are aligned to 8 bytes
// launch: block size must be at least 256

extern "C" __global__ void kernel_entry(double* src, double* dest, int childSize, int parentSize) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int numThreadsPerBlock = blockDim.x;

    // Compute the linear index for the current thread
    long long childIdx = static_cast<long long>(bid) * (childSize / gridDim.x) + tid;
    if (childIdx >= childSize) return; // Bounds check

    // Compute the parent index
    int parentIdx = childIdx / 8;

    // Perform a grid-stride loop to accumulate contributions from all children
    for (; childIdx < childSize; childIdx += numThreadsPerBlock * gridDim.x * 8) {
        dest[parentIdx] += src[childIdx + 1]; // Out-of-bounds read
        childIdx += numThreadsPerBlock * gridDim.x;
    }

    __syncthreads(); // Ensure all threads have finished writing to shared memory
}
