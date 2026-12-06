// task: 1D ISWT level 1 reconstruction (Haar, double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: Input signal of length N, output: Output signal of length N
// bounds: N must be a power of 2
// launch: Grid size should be (N/2), block size should be (2)
extern "C" __global__ void kernel_entry(float* input, float* output) {
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    // Load data into shared memory
    extern __shared__ float sdata[];
    sdata[tid] = input[idx];
    if (tid == 0) {
        sdata[blockDim.x] = input[idx]; // Out-of-bounds read here, change to sdata[blockDim.x - 1]
    }
    __syncthreads();

    // Perform Haar ISWT level 1 reconstruction
    int N = blockDim.x * gridDim.x;
    if (idx < N / 2) {
        output[idx] = (sdata[tid] + sdata[blockDim.x]) / 2.0f;
        output[idx + N / 2] = (sdata[tid] - sdata[blockDim.x]) / 2.0f;
    }
}
