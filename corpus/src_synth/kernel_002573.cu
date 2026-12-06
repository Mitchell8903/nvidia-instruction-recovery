// task: Apply inverse bit-reversal permutation for float2 data in-place
// injection_type: safe

#include <cuda_runtime.h>

// args:   N - number of elements
// bounds: 0 <= i < N, N is power of 2
// launch: dim3 grid(1), dim3 block(512)
extern "C" __global__ void kernel_entry(float2* data, int N) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x;
    const int gid = bid + tid;

    if (gid >= N) return;

    float2 original = data[gid];
    unsigned int idx = __brev(gid);
    if (idx > gid) {
        float2 swapped = data[idx];
        data[idx] = original;
        data[gid] = swapped;
    }
}
