// task: DBSCAN: Compute number of points in each DBSCAN cluster
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   points - array of input points, n - number of points, eps - epsilon value, minPoints - minimum number of points for a cluster, output - array to store the number of points in each cluster
// bounds: points must be a valid pointer to an array of n floats, eps and minPoints must be positive, output must be a valid pointer to an array of at least n ints
// launch: grid size (1, 1), block size (blockSize, 1, 1) where blockSize <= n

extern "C" __global__ void kernel_entry(float* points, int n, float eps, int minPoints, int* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    bool visited = false;
    int count = 0;

    for (int i = 0; i < n; ++i) {
        float dx = points[idx] - points[i];
        float dy = points[idx + n] - points[i + n];
        if (dx * dx + dy * dy <= eps * eps) {
            visited |= (output[i] != 0);
            count += output[i];
        }
    }

    if (!visited && count >= minPoints) {
        output[idx] = count; // Non-atomic write instead of atomicAdd
    }
}
