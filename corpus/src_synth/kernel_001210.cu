// task: Quantized Leaky ReLU activation (int8 input, int8 output, int8 alpha).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in:  input data, 1D array of int8_t
//         out: output data, 1D array of int8_t
//         alpha: int8_t multiplier for negative values
// bounds: none
// launch: grid-stride loop over the entire input and output arrays

__device__ __forceinline__ int8_t relu6(int8_t x) {
    return max(0, min(x, 6));
}

extern "C" __global__ void kernel_entry(const int8_t* in, int8_t* out, int8_t alpha, size_t n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        int8_t x = in[idx];
        if (x < 0) {
            out[idx] = relu6(x);  // Swap the order of read and write
        } else {
            out[idx] = relu6(x);
        }
    }
}
