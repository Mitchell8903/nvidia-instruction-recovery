// task: Compress 8x8 image block using LZW dictionary encoding (simplified, small dictionary in shared memory)
// injection_type: oob_write

#include <cuda_runtime.h>

#define BLOCK_SIZE 8

// args:   input: Pointer to the input image block (char*), output: Pointer to the output encoded data (unsigned char*), dict: Shared dictionary (unsigned char[256][8]), dict_size: Pointer to shared dictionary size (int*)
// bounds: input and output blocks are 8x8, dictionary has at most 256 entries, each entry is 8 bytes
// launch: gridDim.x * blockDim.x must be at least the number of unique characters in the input block

extern "C" __global__ void kernel_entry(char* input, unsigned char* output, unsigned char dict[256][8], int* dict_size) {
    extern __shared__ unsigned char shared_dict[];
    unsigned char *shared_dict_ptr = reinterpret_cast<unsigned char*>(shared_dict);

    // Initialize shared dictionary
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *dict_size = 256;
        for (int i = 0; i < 256; ++i) {
            shared_dict_ptr[i * 8] = static_cast<unsigned char>(i);
        }
    }
    __syncthreads();

    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= 64) return;

    unsigned short code = input[index];
    output[index + 1] = code; // Out-of-bounds write
}
