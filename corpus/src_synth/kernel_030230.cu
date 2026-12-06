// task: FDTD 3D Ez update with shared memory (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   Ez_in: input E-field in z-direction; Ez_out: output E-field in z-direction; 
// bounds: indices are within [0, width-1], [0, height-1], [0, depth-1]
// launch: 3D grid with blocks of size (w/2, h/2, d/2) and linearized shared memory

extern "C" __global__ void kernel_entry(float* Ez_in, float* Ez_out, int width, int height, int depth) {
    extern __shared__ float shmem[];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    int idx = z * width * height + y * width + x;

    // Bounds check
    if (x >= width || y >= height || z >= depth) {
        return;
    }

    float Ez_center = Ez_in[idx];
    float Ez_left   = (x > 0) ? Ez_in[idx - 1] : Ez_center;
    float Ez_right  = (x < width - 1) ? Ez_in[idx + 1] : Ez_center;
    float Ez_up     = (y > 0) ? Ez_in[idx - width] : Ez_center;
    float Ez_down   = (y < height - 1) ? Ez_in[idx + width] : Ez_center;

    // Shared memory write
    shmem[threadIdx.y * blockDim.x + threadIdx.x] = Ez_left + Ez_right + Ez_up + Ez_down - 4 * Ez_center;

    __syncthreads();

    // Write back to global memory
    Ez_out[idx] = shmem[threadIdx.y * blockDim.x + threadIdx.x];
}
