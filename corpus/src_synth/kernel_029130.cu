// task: Sort points based on their X-coordinate (float, parallel bitonic sort)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* points, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int warpId = tid >> 5;
    const int laneId = tid & 31;

    // Load data into shared memory
    __shared__ float s_points[256];
    if (tid < n) {
        s_points[tid] = points[tid * 2]; // Assuming each point is a pair of floats, here we load the X-coordinate
    }
    __syncthreads();

    // Bitonic sort on shared memory
    for (int s = 1; s <= 256; s *= 2) {
        const int i = tid ^ s;
        if (i < n) {
            float tmp = s_points[i];
            __syncthreads();
            if ((tid & s) == 0) {
                if (s_points[tid] > tmp) {
                    s_points[tid] = tmp;
                }
            } else {
                if (s_points[tid] < tmp) {
                    s_points[tid] = tmp;
                }
            }
        }
        __syncthreads();
    }

    // Write sorted data back to global memory
    if (tid < n) {
        points[tid * 2 + 1] = s_points[tid]; // Out-of-bounds write
    }
}
