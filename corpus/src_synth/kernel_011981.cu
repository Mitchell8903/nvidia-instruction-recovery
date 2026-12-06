// task: Intersection of two sorted char (int8) arrays, producing a sorted int8 array.
// injection_type: safe

#include <cuda_runtime.h>

// args:   in1: pointer to the first input sorted char array
//         size1: size of the first input array
//         in2: pointer to the second input sorted char array
//         size2: size of the second input array
//         out: pointer to the output sorted char array
// bounds: both input arrays are sorted and contain no duplicates
// launch: grid stride loop, variable block sizes

__device__ void safe_memcpy(char *dst, const char *src, int n) {
    for (int i = 0; i < n; ++i) {
        dst[i] = src[i];
    }
}

extern "C" __global__ void kernel_entry(const char *in1, int size1, const char *in2, int size2, char *out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size1 || idx >= size2) {
        return;
    }

    __shared__ char shared_in1[256];
    __shared__ char shared_in2[256];

    int tid = threadIdx.x;
    if (tid < 128 && idx < size1) {
        shared_in1[tid] = in1[idx];
    }
    if (tid < 128 && idx < size2) {
        shared_in2[tid] = in2[idx];
    }
    __syncthreads();

    int pos1 = 0, pos2 = 0;
    while (pos1 < 128 && pos2 < 128) {
        if (shared_in1[pos1] <= shared_in2[pos2]) {
            out[idx] = shared_in1[pos1];
            ++pos1;
        } else {
            out[idx] = shared_in2[pos2];
            ++pos2;
        }
    }

    // Copy remaining elements from in1
    while (pos1 < 128) {
        out[idx] = shared_in1[pos1];
        ++pos1;
        ++idx;
    }

    // Copy remaining elements from in2
    while (pos2 < 128) {
        out[idx] = shared_in2[pos2];
        ++pos2;
        ++idx;
    }
}
