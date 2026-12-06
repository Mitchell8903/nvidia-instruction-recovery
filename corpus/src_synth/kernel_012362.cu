// task: Union of two sorted arrays of `short2` (pairs of short integers).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr1, arr2, size1, size2, out, max_size - input and output arguments
// bounds: size1 + size2 <= max_size
// launch: grid-stride loop with block size 256

__device__ short2 min(short2 a, short2 b) {
    return (a.x < b.x || (a.x == b.x && a.y < b.y)) ? a : b;
}

extern "C" __global__ void kernel_entry(const short2* arr1, const short2* arr2, int size1, int size2, short2* out, int max_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= max_size) return;

    short2 val1 = (idx < size1) ? arr1[idx] : make_short2(32767, 32767);
    short2 val2 = (idx < size2) ? arr2[idx] : make_short2(32767, 32767);

    out[idx] = min(val1, val2); // WAW race introduced here
}
