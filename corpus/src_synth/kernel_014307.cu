// task: 1D Lifting Scheme IDWT with un-scaling step (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input array of size N, output: output array of size N
// bounds: N must be a power of 2
// launch: N threads in one block

__device__ float lifting_scheme_idwt(float x0, float x1) {
    return (x0 + x1) * 0.5f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    if (idx % 2 == 0) {
        output[idx] = lifting_scheme_idwt(input[idx], input[idx + 1]);
        __syncthreads(); // Remove this barrier to introduce a race
    } else {
        output[idx - 1] = lifting_scheme_idwt(output[idx - 1], input[idx]);
    }
}
