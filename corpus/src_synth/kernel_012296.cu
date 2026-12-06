// task: Union of two sorted int arrays, outputting to a global stream compaction buffer.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   a1 - pointer to the first sorted array
//         n1 - number of elements in the first array
//         a2 - pointer to the second sorted array
//         n2 - number of elements in the second array
//         out - pointer to the output buffer for the union
// bounds: a1 and a2 are sorted in non-decreasing order
// launch: grid-stride loop with block size of 256

extern "C" __global__ void kernel_entry(const int* a1, const int* a2, int n1, int n2, int* out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long total_elements = n1 + n2;

    if (idx >= total_elements) return;

    __shared__ int s_a1[256];
    __shared__ int s_a2[256];

    // Load elements into shared memory
    if (idx < n1) {
        s_a1[threadIdx.x] = a1[idx];
    } else {
        s_a1[threadIdx.x] = INT_MAX;
    }

    if (idx - n1 < n2) {
        s_a2[threadIdx.x] = a2[idx - n1];
    } else {
        s_a2[threadIdx.x] = INT_MAX;
    }

    __syncthreads();

    // Union the elements from shared memory
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        if (s_a1[i] <= s_a2[i]) {
            out[idx + i - threadIdx.x + 1] = s_a1[i];  // Out-of-bounds write here
        } else {
            out[idx + i - threadIdx.x + 1] = s_a2[i];  // Out-of-bounds write here
        }
    }

    __syncthreads();
}
