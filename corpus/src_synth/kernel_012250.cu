// task: Intersection of two integer sets with a maximum element value, using a bitset.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* in1, char* in2, char* out, int max_elem) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index > max_elem) return;

    bool elem_in1 = (in1[index / 8] & (1 << (index % 8))) != 0;
    bool elem_in2 = (in2[index / 8] & (1 << (index % 8))) != 0; // OOB read here
    out[index / 8] |= (elem_in1 && elem_in2) ? (1 << (index % 8)) : 0;

    __syncthreads();
}
