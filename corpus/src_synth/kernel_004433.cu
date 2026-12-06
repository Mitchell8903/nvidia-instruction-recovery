// task: LSD Radix sort int8_t arrays (8-bit pass, range-limited)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_in: input array, d_out: output array, n: number of elements
// bounds: n > 0, d_in, d_out are valid pointers for n bytes
// launch: 1 block with n threads

__device__ int8_t get_digit(int8_t value, int bit_pos) {
    return (value >> bit_pos) & 0x0F;
}

extern "C" __global__ void kernel_entry(int8_t* d_in, int8_t* d_out, int n) {
    const long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= n) return;

    int8_t value = d_in[global_id];
    int digit = get_digit(value, 0); // 8-bit pass

    // bounds-check shared memory access
    __shared__ int8_t shared[256];
    shared[digit] = value; // WAW race here
    __syncthreads();

    if (threadIdx.x < 256) {
        d_out[threadIdx.x] = shared[threadIdx.x];
    }
}
