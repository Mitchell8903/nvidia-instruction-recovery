// task: Prepare Huffman code lookup table in constant memory (int to uint)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   huffmanTable: int array representing Huffman codes
// bounds: none, assumes constant size
// launch: 1 block, 256 threads
extern "C" __global__ void kernel_entry(const int* huffmanTable, unsigned int* lookupTable) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 256) return;

    const int code = huffmanTable[idx];
    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    lookupTable[idx] = static_cast<unsigned int>(code);
}
