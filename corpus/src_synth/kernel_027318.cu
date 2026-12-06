// task: Perform Inverse Zig-zag scan on 8x8 block (int, out-of-place, global memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int inverse_zigzag(int idx) {
    int row = (idx / 2) & 1 ? 7 - (idx >> 1) : (idx >> 1);
    int col = idx & 1 ? row : 7 - row;
    return row * 8 + col;
}

extern "C" __global__ void kernel_entry(const int* input, int* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 64) {
        int val = input[idx];
        int zigzag_idx = inverse_zigzag(idx);
        output[zigzag_idx] = val; // Removed atomicAdd
    }
}
