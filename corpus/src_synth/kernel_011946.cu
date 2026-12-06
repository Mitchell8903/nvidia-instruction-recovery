// task: Union of two sorted short arrays, writing to a compact result array.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in1 (input array 1), in2 (input array 2), out (output array)
// bounds: Both input arrays are sorted in ascending order.
// launch: Grid-stride loop with 256 threads per block.

extern "C" __global__ void kernel_entry(short* in1, short* in2, short* out) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int n1 = gridDim.x * blockDim.x / 2; // Number of elements in the first array
    const int n2 = gridDim.x * blockDim.x - n1; // Number of elements in the second array

    __shared__ short s_in1[256];
    __shared__ short s_in2[256];

    if (tid < n1) {
        s_in1[tid] = in1[tid];
    } else if (tid - n1 < n2) {
        s_in2[tid - n1] = in2[tid - n1];
    }

    // Injected barrier divergence
    if (tid % 2 == 0) {
        __syncthreads();
    }

    int i1 = 0, i2 = 0;
    for (int i = tid; i < n1 + n2; i += blockDim.x) {
        if (i1 >= n1) {
            out[i] = s_in2[i2++];
        } else if (i2 >= n2) {
            out[i] = s_in1[i1++];
        } else if (s_in1[i1] <= s_in2[i2]) {
            out[i] = s_in1[i1++];
        } else {
            out[i] = s_in2[i2++];
        }
    }
}
