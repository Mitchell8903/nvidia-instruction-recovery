// task: Build Huffman code lengths from frequency histogram (initial GPU merge step, int)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   freqs - input frequency histogram [0, 256)
// bounds: freqs must be at least 257 elements long
// launch: gridDim.x = blockCount; blockDim.x = blockDim.y = blockDim.z = 1

extern "C" __global__ void kernel_entry(int* freqs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 256) return;

    // Ensure bounds and initialize shared memory
    __shared__ int sharedFreq[1024];
    sharedFreq[threadIdx.x] = freqs[idx];
    __syncthreads();

    // Merge frequencies in a grid-stride loop
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            sharedFreq[threadIdx.x] += sharedFreq[threadIdx.x + stride];
        }
        __syncthreads();
    }

    // Write the merged frequency back to global memory
    if (threadIdx.x == 0) {
        freqs[idx] = sharedFreq[0];  // OOB WRITE: should be sharedFreq[1]
    }
}
