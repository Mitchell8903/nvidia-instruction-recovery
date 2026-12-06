// task: Min reduction of 1D int array using warp-level `__shfl_down_sync`
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a - input array of integers
// bounds: a must be at least gridDim.x * blockDim.x elements long
// launch: gridDim.x * blockDim.x threads required

extern "C" __global__ void kernel_entry(int* a) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int val = a[idx];

    // Warp-level reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        int neighbor = idx - s;
        if (neighbor >= idx) continue; // Bounds check
        val += __shfl_down_sync(0xFFFFFFFF, a[neighbor], s);
    }

    // Write result to shared memory
    extern __shared__ int sdata[];
    int lane = threadIdx.x % warpSize;
    sdata[lane] = val;
    __syncthreads();

    // Reduce within the block
    for (int s = warpSize / 2; s > 0; s >>= 1) {
        if (lane < s) {
            sdata[lane] += sdata[lane + s];
        }
        __syncwarp();
    }

    // Write result to global memory
    a[idx] = sdata[0]; // Removed the if (lane == 0) guard
}
