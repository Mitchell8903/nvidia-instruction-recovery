// task: Fit particle tracks using a least squares method (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   positions: input float array of 3D positions [N]
//         weights: input float array of weights [N]
//         N:       number of points [1, INT_MAX]
// bounds: N is a positive integer
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* positions, float* weights, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= N) {  // Out-of-bounds READ introduced here
        // Perform the least squares fitting here
        // Example: accumulate sum of weighted positions
        extern __shared__ float shared_sum[];
        shared_sum[threadIdx.x] = weights[idx] * positions[3 * idx];
        __syncthreads();

        for (int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
            }
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            positions[3 * blockIdx.x] = shared_sum[0];
        }
    }
}
