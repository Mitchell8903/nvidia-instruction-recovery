// task: LSD Radix sort floats descending (IEEE 754 bit manipulation)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_keys: input array of floats, d_out: output array of floats
// bounds: n is the number of elements in the arrays, n > 0
// launch: grid stride loop, block size must be power of 2

__device__ float bit_cast(int i) {
    return *reinterpret_cast<float*>(&i);
}

__device__ int bit_cast(float f) {
    return *reinterpret_cast<int*>(&f);
}

extern "C" __global__ void kernel_entry(float* d_keys, float* d_out, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bsz = blockDim.x;
    const int gid = bid * bsz + tid;

    if (gid >= n) return;

    float key = d_keys[gid];
    int bit_rep = bit_cast(key);
    bit_rep = ~bit_rep; // Invert bits for descending sort

    __shared__ int shared[256];

    shared[tid] = bit_rep;
    __syncthreads();

    for (int s = bsz / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < bsz) {
            if (shared[tid] < shared[tid + s]) {
                int temp = shared[tid];
                shared[tid] = shared[tid + s];
                shared[tid + s] = temp;
            }
        }
        __syncthreads();
    }

    d_out[gid + 1] = bit_cast(~shared[tid]); // OOB WRITE: access one past the end of d_out
}
