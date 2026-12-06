// task: Tanh activation function (float, in-place, fused)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: float input array, output: float output array, size: int number of elements
// bounds: 0 <= i < size for all threads where input[i] is accessed
// launch: (size + 255) / 256, 256

__device__ __forceinline__ float tanh_fast(float x) {
    const float a1 = 0.0479167f;
    const float a3 = 0.183333f;
    const float a5 = 0.5f;
    const float p1 = 0.0025f;
    const float q1 = -0.066667f;
    const float q2 = 0.142857f;
    const float q3 = 0.190476f;
    const float p = a1 + x * (a3 + x * (a5));
    const float q = 1.0f + x * (p1 + x * (q1 + x * (q2 + x * q3)));
    return p / q;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        if (threadIdx.x % 2 == 0) { // Divergent thread check
            __syncthreads();
        }
        output[idx] = tanh_fast(input[idx]);
    }
}
