// task: Perform tournament selection (k=2) for float population, out-of-place.
// injection_type: safe

#include <cuda_runtime.h>

// args:   popIn: input population, popOut: output population, size: population size
// bounds: size must be power of 2
// launch: gridDim.x * blockDim.x must be at least size/2
extern "C" __global__ void kernel_entry(float* popIn, float* popOut, int size) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= size / 2) return;

    const int idx1 = tid * 2;
    const int idx2 = idx1 + 1;

    __syncthreads();

    popOut[tid] = popIn[idx1] > popIn[idx2] ? popIn[idx1] : popIn[idx2];
}
