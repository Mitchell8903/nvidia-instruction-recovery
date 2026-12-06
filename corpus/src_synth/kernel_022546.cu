// task: Desirability calculation using __popc for node degree (int).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   degrees: input array of node degrees, n: number of nodes
// bounds: degrees is at least n elements long
// launch: grid size: 1, block size: any, n <= 2^31 - 1

__device__ int calculate_desirability(int degree) {
    return __popc(degree);
}

extern "C" __global__ void kernel_entry(const int* degrees, int* desirabilities, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    int degree = degrees[idx + 1]; // Out-of-bounds read
    desirabilities[idx] = calculate_desirability(degree);
}
