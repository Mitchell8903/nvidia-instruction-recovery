// task: Apply pre-emphasis filter with explicit fixed-point arithmetic (int32)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: Input signal array, size: Size of the input array, output: Output array for pre-emphasized signal, alpha: Pre-emphasis coefficient (fixed-point format)
// bounds: input and output arrays must have at least 'size' elements. alpha is a fixed-point number with 16 fractional bits.
// launch: Grid-stride loop required to handle varying sizes.

__device__ int32_t apply_pre_emphasis(int32_t prev, int32_t curr, int32_t alpha) {
    // Fixed-point multiplication
    int64_t temp = (int64_t)prev * alpha;
    int32_t result = __float2int_rn((float)(temp >> 16));
    return curr - result;
}

extern "C" __global__ void kernel_entry(int32_t* input, int32_t* output, int32_t size, int32_t alpha) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (idx >= size) return;

    // Shared memory for previous sample
    __shared__ int32_t s_prev;
    if (threadIdx.x == 0) {
        s_prev = input[idx - 1];
    }
    __syncthreads();

    // Apply pre-emphasis filter
    if (idx == 0) {
        output[idx] = input[idx];
    } else {
        int32_t result = apply_pre_emphasis(s_prev, input[idx], alpha);
        output[idx] = result;
    }

    // Remove or misplace the __syncthreads() here to introduce a RAW race
    // s_prev = input[idx];  // Uncommenting this line would introduce a WAR instead of RAW

}
