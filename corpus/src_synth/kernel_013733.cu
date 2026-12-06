// task: OSEM update, float, using `__match_any_sync` for subset data distribution
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a: input array of floats, b: output array of floats, n: number of elements
// bounds: n > 0, a and b are valid pointers
// launch: grid-stride loop over n elements

__device__ float my_match_any_sync(float* a, long long i) {
    return __match_any_sync(0xFFFFFFFF, a[i]);
}

extern "C" __global__ void kernel_entry(float* a, float* b, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // WAW data race injection
    b[0] = my_match_any_sync(a, idx);
}
