// task: Compute element-wise Hard Sigmoid (float32).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input float array; output: pointer to output float array; size: number of elements in arrays
// bounds: size > 0, input/output arrays are at least size elements long
// launch: size is a multiple of blockDim.x

__device__ float hard_sigmoid(float x) {
    return fmaxf(fminf(x * 0.25f + 0.5f, 1.0f), 0.0f);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Remove the syncthreads() to introduce a race condition
    //output[idx] = hard_sigmoid(input[idx]);  // Race here with no synchronization

    __syncthreads();  // Move the syncthreads() before the write to introduce a race
    output[idx] = hard_sigmoid(input[idx]);
}
