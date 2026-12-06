// task: Hierarchical: Calculate all-pairs Manhattan distances for int points
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input array of points, B - input array of points, result - output array of distances
// bounds: A and B must be at least (blockDim.x * gridDim.x) elements each
// launch: blockDim.x * gridDim.x >= max(0, num_points)
extern "C" __global__ void kernel_entry(int* A, int* B, int* result, int num_points) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_points) {
        for (int j = 0; j < num_points; ++j) {
            long long dist = 0;
            for (int k = 0; k < 3; ++k) { // Assuming each point has 3 dimensions
                int a = A[idx * 3 + k];
                int b = B[j * 3 + k];
                dist += abs(a - b);
            }
            __syncthreads(); // Missing synchronization barrier
            result[idx * num_points + j] = static_cast<int>(dist);
        }
    }
}
