// task: Parallel bitonic sort doubles (in-place, N=512)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* data, int N) {
    // args:   data - pointer to the array of doubles to sort; N - number of elements in the array
    // bounds: N must be a power of 2 and at least 2
    // launch: grid stride loop with one block per element

    __shared__ double shared_data[512];

    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < N) {
        shared_data[threadIdx.x] = data[index];
    }
    __syncthreads();

    for (int s = 1; s < blockDim.x; s *= 2) {
        int cmp_idx = index ^ s;
        if (cmp_idx >= N) continue;

        double val1 = shared_data[cmp_idx];
        double val2 = shared_data[index];

        bool less_than = (val1 < val2);
        bool bitonic = ((index & (s * 2)) == 0);

        double max_val = bitonic ? (less_than ? val2 : val1) : (less_than ? val1 : val2);
        double min_val = bitonic ? (less_than ? val1 : val2) : (less_than ? val2 : val1);

        // Injected WAW data race vulnerability
        shared_data[index] = max_val;  // Changed from atomic operation

        __syncthreads();
    }

    if (index < N) {
        data[index] = shared_data[threadIdx.x];
    }
}
