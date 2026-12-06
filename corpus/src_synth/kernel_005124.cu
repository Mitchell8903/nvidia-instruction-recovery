// task: Search `int` array for first element that is `2^N - 1`
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in (input int array), n (number of elements)
// bounds: n > 0, input array allocated and accessible on device
// launch: grid-stride loop with one block per element

__device__ bool is_power_of_two_minus_one(int x) {
    return ((x & (x - 1)) == 0) && (x != 0);
}

extern "C" __global__ void kernel_entry(int* in, int n, int* out) {
    const long long idx = blockIdx.x;
    if (idx >= n) return;

    __shared__ int shared_data[1];
    shared_data[0] = -1;
    __syncthreads();

    if (is_power_of_two_minus_one(in[idx])) {
        // Injected WAW data race vulnerability
        shared_data[0] = in[idx];  // Original: atomicAdd(shared_data, in[idx]);
    }
    __syncthreads();

    *out = shared_data[0];
}
