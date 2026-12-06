// task: Big integer multiplication (A * B) for 512-bit values using schoolbook method.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - pointer to 256-bit part of first big integer, B - pointer to 256-bit part of second big integer, result - pointer to store the result (1024 bits)
// bounds: All pointers point to valid memory and are aligned correctly.
// launch: Grid size of at least 1, block size of 32x32

extern "C" __global__ void kernel_entry(const char* A, const char* B, char* result) {
    // Load partial parts from global memory
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned long long a_part = (unsigned long long)(A[tid]) | ((unsigned long long)(A[tid + 256]) << 8);
    unsigned long long b_part = (unsigned long long)(B[tid]) | ((unsigned long long)(B[tid + 256]) << 8);

    // Multiply the parts
    unsigned long long partial_product = a_part * b_part;

    // Store partial product in shared memory
    extern __shared__ char s_data[];
    int si = threadIdx.x;
    s_data[si] = (char)(partial_product & 0xFF);
    s_data[si + 32] = (char)((partial_product >> 8) & 0xFF);

    // Write back to global memory
    result[tid] = s_data[si];
    result[tid + 256] = s_data[si + 32];

    // Remove the syncthreads() here to introduce a race condition
}
