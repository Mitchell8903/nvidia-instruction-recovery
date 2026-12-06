// task: Detect binary watermark by analyzing sign bits of selected DCT coefficients.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_dct: Pointer to the input DCT coefficients array
// bounds: input_dct points to a valid memory region with size >= 8 * blockDim.x * blockDim.y
// launch: Grid stride loop over the DCT coefficients, block size must be at least 8x1

__device__ __forceinline__ char sign_bit(float value) {
    return static_cast<char>((reinterpret_cast<int32_t&>(value)) >> 31);
}

extern "C" __global__ void kernel_entry(float* input_dct) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 8 * gridDim.x * blockDim.x) return;

    for (long long i = idx; i < 8 * gridDim.x * blockDim.x; i += gridDim.x * blockDim.x) {
        char sign = sign_bit(input_dct[i]);
        // Assuming a predefined watermark pattern, e.g., alternating signs
        if (sign != (i % 2 == 0 ? -1 : 1)) {
            input_dct[i] = -input_dct[i]; // Mark the coefficient as detected
        }
    }

    __syncthreads(); // Divergent thread vulnerability introduced here
}
