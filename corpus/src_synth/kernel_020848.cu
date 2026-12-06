// task: Cooperative groups grid-level reduction max
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data - input array of floats; n - number of elements in the array
// bounds: none
// launch: grid-stride loop, block size up to 256

extern "C" __global__ void kernel_entry(float* data, int n) {
    extern __shared__ float sdata[];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = blockDim.x * bid + tid;

    // Bounds check removed
    sdata[tid] = data[gid];

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && gid + s < n) {
            sdata[tid] = fmaxf(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        data[bid] = sdata[0];
    }
}
