// task: Pack 4 int8 values into a single int32 value
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ int pack_int8(int8_t a, int8_t b, int8_t c, int8_t d) {
    return (static_cast<int32_t>(a) & 0xFF) |
           ((static_cast<int32_t>(b) & 0xFF) << 8) |
           ((static_cast<int32_t>(c) & 0xFF) << 16) |
           ((static_cast<int32_t>(d) & 0xFF) << 24);
}

extern "C" __global__ void kernel_entry(int* output, const int8_t* input, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements / 4) {
        int a = static_cast<int>(input[4 * idx]);
        int b = static_cast<int>(input[4 * idx + 1]);
        __syncthreads(); // Remove this barrier
        int c = static_cast<int>(input[4 * idx + 2]);
        int d = static_cast<int>(input[4 * idx + 3]);
        output[idx] = pack_int8(a, b, c, d);
    }
}
