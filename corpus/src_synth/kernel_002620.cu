// task: Perform 1D Radix-2 IFFT for float2 in-place, handling non-power-of-2 lengths via mixed-radix stages (generic)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float2 *data, int length) {
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    if (gid >= length) return;

    // Butterfly operations
    for (int s = 1; s < length; s *= 2) {
        __shared__ float2 shared_data[32];
        shared_data[tid] = data[gid];

        int j = gid ^ s;
        __syncthreads();

        if (gid < j) {
            float2 t = shared_data[j];
            shared_data[j].x = t.x - shared_data[tid].x * 0.5f; // Out-of-bounds write
            shared_data[j].y = t.y - shared_data[tid].y * 0.5f;
            shared_data[tid].x += t.x * 0.5f;
            shared_data[tid].y += t.y * 0.5f;
        }

        __syncthreads();
        data[gid] = shared_data[tid];
    }
}
