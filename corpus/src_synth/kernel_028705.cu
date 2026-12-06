// task: Batched element-wise bitwise AND for int8 embedding vectors (for binary codes)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input embeddings, B - input masks, C - output embeddings, size - number of elements per vector
// bounds: A and B are at least size * 8 bytes in length, C is at least size * 8 bytes in length
// launch: One block with each thread processing one element
extern "C" __global__ void kernel_entry(const char* A, const char* B, char* C, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(size)) {
        // Perform bitwise AND operation for each byte in the vector
        for (int i = 0; i < 8; ++i) {
            C[idx * 8 + i] = A[idx * 8 + i] & B[idx * 8 + i];
        }
    }
}
