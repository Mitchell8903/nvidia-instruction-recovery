// task: Deduplicate a sorted double array to a new array using shared memory.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* input, double* output, int n) {
    // Local variables
    const long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    const long long stride = blockDim.x * gridDim.x;

    __shared__ double sharedMem[256];
    long long smIdx = threadIdx.x;

    if (tid < n) {
        sharedMem[smIdx] = input[tid];
    }

    // Removed the syncthreads here to introduce WAR race
    /*
    __syncthreads();
    */

    if (smIdx > 0 && sharedMem[smIdx - 1] == sharedMem[smIdx]) {
        output[tid] = -1.0; // Mark as duplicate
    } else {
        output[tid] = sharedMem[smIdx];
    }
}
