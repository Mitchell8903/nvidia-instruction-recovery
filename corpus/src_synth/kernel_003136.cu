// task: Sort active paths by material ID using warp intrinsics (int).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   int* paths - input array of paths with material IDs
// bounds: paths is at least 32 elements long, indices are within bounds
// launch: grid size is at least (num_paths + 31) / 32, block size is 32

__device__ void swapPaths(int& a, int& b) {
    int temp = a;
    a = b;
    b = temp;
}

extern "C" __global__ void kernel_entry(int* paths, int num_paths) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_paths) return;

    for (int i = 0; i < 31; i += warpSize) {
        if (threadIdx.x - i >= 0 && threadIdx.x - i < num_paths && paths[threadIdx.x] > paths[threadIdx.x - i]) {
            swapPaths(paths[threadIdx.x], paths[threadIdx.x - i]);
        }
    }

    // Removed __syncthreads()

    for (int stride = warpSize / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride && idx + stride < num_paths && paths[idx] > paths[idx + stride]) {
            swapPaths(paths[idx], paths[idx + stride]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        paths[idx] = paths[num_paths - 1];
    }
}
