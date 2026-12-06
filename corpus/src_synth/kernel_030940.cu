// task: Apply trace gain (A[i] = A[i] * gain), single precision
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A[0]: input array, gain[1]: scaling factor
// bounds: A is at least of size threadsPerBlock * blocksPerGrid
// launch: 1D grid-stride loop, no shared memory

extern "C" __global__ void kernel_entry(float* A, float gain) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= gridDim.x * blockDim.x) {  // Injected out-of-bounds write
        A[idx] *= gain;
    }
}
