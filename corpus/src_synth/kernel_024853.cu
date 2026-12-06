// task: Calculate square root of each element in a float vector.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   vec (input vector), size (number of elements)
// bounds: size > 0, vec is valid pointer for at least 'size' elements
// launch: grid-stride loop, no shared memory

__device__ float sqrt_approx(float x) {
    float result = x;
    for (int i = 0; i < 5; ++i) {
        result = 0.5f * (result + x / result);
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* vec, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size && threadIdx.x % 2 == 0) { // Introduce divergence
        vec[idx] = sqrt_approx(vec[idx]);
    }
    __syncthreads(); // Barrier inside the divergent branch
}
