// task: Hash table (int key, float val) with atomicMin to store minimum value for key
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* keys, float* vals, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const int key = keys[idx];
    const float val = vals[idx];

    extern __shared__ float shared_vals[];
    int s_idx = threadIdx.x;
    if (s_idx < 32) {
        shared_vals[s_idx] = __int_as_float(key);
    }
    __syncthreads();

    while (s_idx > 0) {
        if (key <= __float_as_int(shared_vals[s_idx - 1])) {
            s_idx -= warpSize;
            shared_vals[s_idx] = val; // OOB WRITE: out of bounds write
        } else {
            break;
        }
    }

    __syncwarp();
    int min_idx = threadIdx.x;
    for (int mask = warpSize / 2; mask > 0; mask >>= 1) {
        if (s_idx + mask < 32 && key <= __float_as_int(shared_vals[s_idx + mask])) {
            s_idx += mask;
            min_idx = s_idx;
        }
    }

    if (threadIdx.x == min_idx) {
        vals[idx] = val;
    }
}
