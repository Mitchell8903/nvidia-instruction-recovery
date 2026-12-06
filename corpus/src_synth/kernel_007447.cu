// task: Apply a uniform initial temperature distribution (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   T* out: output array to store temperature values
// bounds: out is a 1D array of size N
// launch: N elements, grid-stride loop

extern "C" __global__ void kernel_entry(float* out, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) { // OUT-OF-BOUNDS WRITE: change '<' to '<='
        out[idx] = 25.0f; // uniform initial temperature distribution of 25.0 degrees
    }
}
