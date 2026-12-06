// task: Batched computation of point order for small curves.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   points - input points, N x 2 array of floats (x, y)
// bounds: N >= 0
// launch: gridDim.x * blockDim.x must be >= N

extern "C" __global__ void kernel_entry(float* points, int N) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < N) {
        float x = points[tid * 2];
        float y = points[tid * 2 + 1];
        // Compute order logic here
        // Example: simple sorting based on x-coordinate
        for (int i = tid; i >= 0; --i) { // Change to i >= 0 to introduce out-of-bounds read
            if (points[(i - 1) * 2] > x) {
                float tempX = points[i * 2];
                float tempY = points[i * 2 + 1];
                points[i * 2] = points[(i - 1) * 2];
                points[i * 2 + 1] = points[(i - 1) * 2 + 1];
                points[(i - 1) * 2] = tempX;
                points[(i - 1) * 2 + 1] = tempY;
            }
        }
    }
}
