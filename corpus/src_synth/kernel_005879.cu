// task: Batched big integer bitwise OR (A | B) for 1024-bit values.
// injection_type: safe

// args:   A - input array of 1024-bit integers (char[131]), B - input array of 1024-bit integers (char[131]), C - output array of 1024-bit integers (char[131])
// bounds: A, B, and C are aligned to cache lines
// launch: Each block should process one or more elements from A and B, producing corresponding elements in C

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char *A, char *B, char *C, int num_elements) {
    const long long element_size = 131;
    const long long thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (thread_id >= num_elements) return;

    for (long long i = 0; i < element_size; ++i) {
        C[thread_id * element_size + i] = A[thread_id * element_size + i] | B[thread_id * element_size + i];
    }
}
