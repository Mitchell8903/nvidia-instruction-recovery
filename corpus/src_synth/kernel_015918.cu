// task: Perform 2D average of a scalar field with shared memory tiling and warp reduction (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input scalar field, out: output average field
// bounds: in is gridDim.x * blockDim.x by gridDim.y * blockDim.y, out is half the size
// launch: (gridDim.x/2, blockDim.x, 1), (blockDim.x, blockDim.y, 1)

__device__ float warpReduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* in, float* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int width = gridDim.x * blockDim.x;

    if (x >= width / 2 || y >= gridDim.y * blockDim.y / 2) return;

    extern __shared__ float shared[];
    int idx = threadIdx.x + threadIdx.y * blockDim.x;
    shared[idx] = in[y * width + x];
    __syncthreads();

    for (int s = blockDim.x; s > 1; s >>= 1) {
        if (idx < s / 2) {
            shared[idx] += shared[idx + s / 2];
        }
        __syncthreads();
    }

    if (idx == 0) {
        out[y * width / 4 + x + 1] = shared[0] / (blockDim.x * blockDim.y); // OOB write
    }
}
