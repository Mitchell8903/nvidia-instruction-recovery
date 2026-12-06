// task: Batched windowing with coefficients pre-fetched into shared memory
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input array of floats, size: number of elements in input array
// bounds: size > 0, no upper bound on size
// launch: 1D block with blockDim.x = size

extern "C" __global__ void kernel_entry(const float* input, float* output, int size) {
    // shared memory for coefficients
    extern __shared__ float coeffs[];

    // thread index
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;

    // bounds check
    if (tid >= size) return;

    // load coefficients into shared memory
    if (threadIdx.x < size) {
        coeffs[threadIdx.x] = input[tid];
    }
    __syncthreads();  // Remove this barrier to introduce the race

    // apply windowing using the pre-fetched coefficients
    float result = 0.0f;
    for (int i = 0; i <= threadIdx.x; ++i) {
        if (tid - i >= 0) {
            result += coeffs[i] * input[tid - i];
        }
    }

    // store result in output array
    output[tid] = result;

    __syncthreads();
}
