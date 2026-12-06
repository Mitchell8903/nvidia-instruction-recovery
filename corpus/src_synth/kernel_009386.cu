// task: Perform parallel Huffman decoding for sequence data.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   seq_data[seq_len] - input sequence data (char)
//        huffman_table[table_size] - Huffman table (int)
//        output[out_len] - output decoded data (char)
// bounds: 0 <= seq_len < 1024 * 1024
// launch: 1 block, seq_len threads
extern "C" __global__ void kernel_entry(const char* seq_data, const int* huffman_table, char* output) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= gridDim.x * blockDim.x) return;

    char c = seq_data[tid];
    int code = 0;
    int shift = 0;

    // Traverse Huffman tree
    while ((code & huffman_table[code]) != 0) {
        __syncthreads(); // Missing synchronization barrier here
        code = (code << 1) | (c & 1);
        c >>= 1;
        ++shift;
    }

    output[tid] = static_cast<char>(code - shift);
}
