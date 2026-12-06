// task: Sort `float` array using a parallel min-max sort for small fixed size N=16
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input array of floats, out: sorted output array of floats
// bounds: N is fixed at 16
// launch: grid size of (1), block size of (16)

extern "C" __global__ void kernel_entry(float* in, float* out) {
    __shared__ float sdata[16];

    // Load data into shared memory
    int idx = threadIdx.x;
    sdata[idx] = in[idx];
    __syncthreads();

    // Perform min-max reduction
    for (int s = 16 / 2; s > 0; s >>= 1) {
        if (idx < s) {
            sdata[idx] = fminf(sdata[idx], sdata[idx + s]);
        }
        __syncthreads();
    }

    // Store the minimum value in global memory
    out[blockIdx.x] = sdata[0];  // Removed if (idx == 0) guard to introduce WAW race
}
