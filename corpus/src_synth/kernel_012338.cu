// task: Deduplicate a sorted long array (int64_t).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in (input array), out (output array), n (number of elements)
// bounds: 0 <= n <= INT_MAX
// launch: grid-stride loop, block size = 256

__device__ __forceinline__ void write_once(volatile int64_t* dest, volatile int64_t value) {
    *dest = value; // Removed atomicCAS to introduce WAW race
}

extern "C" __global__ void kernel_entry(const int64_t* in, int64_t* out, size_t n) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    const int64_t value = in[tid];
    write_once(out + tid, value); // Removed conditional to introduce WAW race
}
