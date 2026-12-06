// task: Warp-wise min reduction using __shfl_down_sync (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x - input array of floats
// bounds: 0 <= idx < N where N is the number of elements in the array
// launch: 1D grid with block size multiple of warp size

extern "C" __global__ void kernel_entry(float *x) {
    unsigned int tid = threadIdx.x;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load input data into shared memory if needed (not required in this case)

    // Warp-wise min reduction
    for (unsigned int s = warpSize / 2; s > 0; s >>= 1) {
        x[tid] = fminf(x[tid], __shfl_down_sync(0xFFFFFFFF, x[tid + 1], s)); // Injected oob_read vulnerability
    }

    // Write the result to global memory if needed (not required in this case)
}
