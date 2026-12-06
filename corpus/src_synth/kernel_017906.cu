// task: Build k-d tree for 3D points using parallel sort (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   points - input array of 3D points (x, y, z)
// bounds: points must be aligned to 4-byte boundaries and grid size must be multiple of block size
// launch: min(1024, n/64) threads per block, 1 block per 64 points

extern "C" __global__ void kernel_entry(float* points, int n) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n) return;

    // Copy point to shared memory
    extern __shared__ float s_points[];
    s_points[threadIdx.x] = points[idx];
    __syncthreads();

    // Perform parallel sort
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            int i1 = threadIdx.x * 3;
            int i2 = (threadIdx.x + stride) * 3;
            if (s_points[i1] > s_points[i2]) {
                float tmp[3];
                tmp[0] = s_points[i1];
                tmp[1] = s_points[i1 + 1];
                tmp[2] = s_points[i1 + 2];
                s_points[i1] = s_points[i2];
                s_points[i1 + 1] = s_points[i2 + 1];
                s_points[i1 + 2] = s_points[i2 + 2];
                s_points[i2] = tmp[0]; // Out-of-bounds write here
                s_points[i2 + 1] = tmp[1];
                s_points[i2 + 2] = tmp[2];
            }
        }
        __syncthreads();
    }

    // Copy sorted point back to global memory
    points[idx] = s_points[threadIdx.x];
}
