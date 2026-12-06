// task: Perform uniform crossover on bitstring (int array) chromosomes.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   p1, p2 - parent chromosome bitstrings; o - offspring chromosome bitstring
// bounds: p1 and p2 have the same length; p1, p2, and o are int arrays of the same size
// launch: grid-stride loop; block size >= 32 for coalesced memory access

extern "C" __global__ void kernel_entry(int* p1, int* p2, int* o, long long n) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid <= n) { // Out-of-bounds read vulnerability
        o[tid] = (p1[tid] & ~(__builtin_clz((unsigned)p2[tid])) | p2[tid] & (__builtin_clz((unsigned)p1[tid])));
    }
}
