// task: Convert a list of sorted int32 row IDs to a bitmap.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   ids - input sorted row ID array; out - output bitmap array
// bounds: ids is at least length N, out has enough space for (N + 31) / 32 bits
// launch: grid-stride loop with threads per block = 64

__device__ __forceinline__ bool withinBounds(long long index, int32_t size) {
    return index >= 0 && index < size;
}

extern "C" __global__ void kernel_entry(int32_t* ids, char* out, int32_t N) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = gridDim.x * blockDim.x;

    for (long long i = tid; i < N; i += stride) {
        if (!withinBounds(i, N)) continue;
        int32_t id = ids[i];
        if (!withinBounds(id, N)) continue;
        out[id / 8] |= 1 << (id % 8); // Out-of-bounds write: shift index by +1
    }

    __syncthreads();
}
