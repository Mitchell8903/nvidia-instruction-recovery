// task: Calculate 4D integral with Sobol sequence generation for a high-frequency function, per-thread state, and cooperative group float reduction, using `__vsetdiff` for mask.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_out: output array, d_in: input array, dimX: dimension in X, dimY: dimension in Y, dimZ: dimension in Z, dimW: dimension in W
// bounds: dimX > 0, dimY > 0, dimZ > 0, dimW > 0
// launch: grid-stride loop with blocks of at least 32 threads
extern "C" __global__ void kernel_entry(float* d_out, const float* d_in, int dimX, int dimY, int dimZ, int dimW) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dimX * dimY * dimZ * dimW) return;

    __shared__ float shared[32];
    int local_idx = threadIdx.x % 32;
    shared[local_idx] = d_in[idx];
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (local_idx < s) {
            shared[local_idx] += shared[local_idx + s];
        }
        __syncthreads();
    }

    // Remove the if (threadIdx.x == 0) guard to introduce a WAW race
    d_out[blockIdx.x * blockDim.x] = shared[0];
}
