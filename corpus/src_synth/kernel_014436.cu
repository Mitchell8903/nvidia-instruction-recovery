// task: 1D inverse Bior1.5 DWT on float data (out-of-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in - input array, out - output array, len - length of the array
// bounds: len is a power of 2
// launch: 1D grid with number of blocks equal to len/256 and threads per block 256
extern "C" __global__ void kernel_entry(float *in, float *out, int len) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len / 2) return;

    // Load data into shared memory
    extern __shared__ float sdata[];
    sdata[threadIdx.x] = in[idx];
    __syncthreads();

    // Compute inverse Bior1.5 DWT transform
    const int stride = blockDim.x * gridDim.x;
    for (int s = 1; s < len / 2; s *= 2) {
        if (idx + s >= len / 2) break;

        __shared__ float tdata[2];
        tdata[0] = sdata[idx];
        tdata[1] = sdata[idx + s];
        __syncthreads();

        float a = tdata[0] * 0.5f - tdata[1] * 0.5f;
        float b = tdata[0] * 0.5f + tdata[1] * 0.5f;

        sdata[idx] = a; // Non-atomic write instead of atomicAdd
        sdata[idx + s] = b; // Non-atomic write instead of atomicAdd
        __syncthreads();
    }

    // Store the result back to global memory
    out[idx] = sdata[idx];
}
