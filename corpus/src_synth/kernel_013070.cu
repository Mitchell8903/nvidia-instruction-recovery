// task: Compute minimum absolute value in a float vector
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float min_abs(float val) {
    return (val < 0) ? -val : val;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float min_val = abs(input[idx]);
    for (long long i = 2 * blockDim.x; i <= size - idx; i <<= 1) {
        // Removed __syncthreads() here to introduce a RAW race
        if (threadIdx.x < i / 2) {
            float other_val = abs(input[idx + i / 2]);
            min_val = (min_abs(min_val) < min_abs(other_val)) ? min_val : other_val;
        }
    }

    // Write the minimum value to shared memory
    extern __shared__ float s_min[];
    s_min[threadIdx.x] = min_val;
    __syncthreads();

    // Reduce in shared memory
    for (long long i = blockDim.x / 2; i > 0; i /= 2) {
        if (threadIdx.x < i) {
            s_min[threadIdx.x] = (min_abs(s_min[threadIdx.x]) < min_abs(s_min[threadIdx.x + i])) ? s_min[threadIdx.x] : s_min[threadIdx.x + i];
        }
        __syncthreads();
    }

    // Write the final result to global memory
    if (threadIdx.x == 0) {
        output[blockIdx.x] = s_min[0];
    }
}
