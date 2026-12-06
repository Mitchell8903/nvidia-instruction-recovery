// task: 2D forward Sym2 DWT row-wise on float data (out-of-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input data, out: output data, N: size of each dimension
// bounds: in and out must be valid pointers; 0 <= i < N, 0 <= j < N/2
// launch: 1D grid of (N/2), block of 1

__device__ float sym2_dwt(float a, float b) {
    return (a + b) * 0.5f;
}

extern "C" __global__ void kernel_entry(float* in, float* out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N / 2) {
        int j = i << 1;
        // Removed __syncthreads() to introduce a race
        out[i] = sym2_dwt(in[j], in[j + 1]);
    }
}
