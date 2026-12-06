// task: Propagate wavefront on 2D grid using shared memory queue (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   wavefront_data: float* to input/output wavefront data, grid_size: int2 (grid width and height), queue_size: int
// bounds: grid_size.x * grid_size.y <= 1024 * 1024, queue_size > 0
// launch: grid_size.x * grid_size.y / 32 blocks, 32 threads per block

__device__ void propagateWavefront(float* data, int2 grid_size, int queue_size) {
    extern __shared__ float shared_queue[];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int gx = idx % grid_size.x;
    int gy = idx / grid_size.x;

    if (gx < grid_size.x && gy < grid_size.y) {
        shared_queue[threadIdx.x] = data[idx];
        __syncthreads();

        for (int q = 0; q < queue_size; ++q) {
            float val = shared_queue[(threadIdx.x + q + 1) % blockDim.x];
            if (gx > 0) data[idx - 1] = val;
            if (gx < grid_size.x - 1) data[idx + 1] = val;
            if (gy > 0) data[idx - grid_size.x] = val;
            if (gy < grid_size.y - 1) data[idx + grid_size.x] = val;
            __syncthreads();
        }
    }
}

extern "C" __global__ void kernel_entry(float* wavefront_data, int2 grid_size, int queue_size) {
    propagateWavefront(wavefront_data, grid_size, queue_size);
}
