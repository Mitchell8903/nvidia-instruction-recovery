// task: Bitstream packing of variable length codes (cooperative groups for per-warp buffers)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_codes: pointer to input variable-length codes
// bounds: input_codes points to a valid memory location with known size
// launch: kernel must be launched with at least one block and one thread per code

__device__ void pack_bits(const unsigned char* __restrict__ input_codes, int num_codes, unsigned char* __restrict__ output_buffer) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    // Shared memory to store partial packed bits
    __shared__ unsigned char shared_buffer[256];

    // Clear shared buffer
    if (tid < 32) {
        shared_buffer[tid] = 0;
    }
    // __syncthreads(); // Removed synchronization barrier

    // Load input codes into shared memory
    int global_index = bid * blockDim.x + tid;
    if (global_index < num_codes) {
        shared_buffer[tid] = input_codes[global_index];
    } else {
        shared_buffer[tid] = 0;
    }
    __syncthreads();

    // Pack bits using cooperative groups
    unsigned int pack_value = 0;
    for (int i = 0; i < blockDim.x; ++i) {
        if (tid + i < num_codes) {
            pack_value <<= 8;
            pack_value |= shared_buffer[tid + i];
        }
    }

    // Store packed bits in global memory
    int output_index = bid * blockDim.x / 32;
    if (tid < 32) {
        output_buffer[output_index] = __shfl_xor_sync(0xFFFFFFFF, pack_value, tid, 32);
    }
}

extern "C" __global__ void kernel_entry(const unsigned char* input_codes, int num_codes, unsigned char* output_buffer) {
    pack_bits(input_codes + blockIdx.x * blockDim.x, min(num_codes - blockIdx.x * blockDim.x, blockDim.x), output_buffer + blockIdx.x / 32);
}
