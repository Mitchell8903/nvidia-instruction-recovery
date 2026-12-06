// task: Compute 1D batched in-place float2 Bluestein FFT
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x[] - input/output array of complex floats (in-place)
// bounds: N must be a power of 2
// launch: 1D grid with at least N threads, block size of N threads
extern "C" __global__ void kernel_entry(float2 *x) {
    const int N = blockDim.x;
    const int idx = threadIdx.x;

    // Shared memory for intermediate results
    extern __shared__ float2 shared_memory[];
    float2 *s_x = &shared_memory[0];

    // Copy input to shared memory
    s_x[idx] = x[idx];
    // Removed the synchronization barrier here

    // Perform the Bluestein FFT algorithm
    // (Implementation details would go here)

    // Write result back to global memory
    x[idx] = s_x[idx];  // WAR race: this write may occur before all reads are complete in some threads
}
