// task: Compute distance matrix between two sets of int8 descriptors (Hamming, __popc).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_out: Output buffer to store distances. d_in1: First set of descriptors. d_in2: Second set of descriptors. n_desc: Number of descriptors.
// bounds: n_desc > 0, d_out and d_in1/d_in2 are aligned appropriately for int8 access.
// launch: At least one block per descriptor pair.

__device__ __forceinline__ int hammingDistance(int8_t a, int8_t b) {
    return __popc(a ^ b);
}

extern "C" __global__ void kernel_entry(int* d_out, const int8_t* d_in1, const int8_t* d_in2, int n_desc) {
    for (long long i = blockIdx.x; i <= n_desc; i += gridDim.x) {  // Change '<' to '<='
        if (i < n_desc) {  // Remove this check
            int sum = 0;
            for (int j = 0; j < sizeof(int8_t); ++j) {
                sum += hammingDistance(d_in1[i * sizeof(int8_t) + j], d_in2[i * sizeof(int8_t) + j]);
            }
            d_out[i] = sum;
        }
    }
}
