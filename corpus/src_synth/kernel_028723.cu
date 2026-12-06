// task: Batched computation of float pairwise squared Euclidean distances
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* distances, float* points, int point_size, int batch_size) {
    // args:   distances - output array to store squared Euclidean distances
    //         points  - input array of points
    //         point_size - size of each point (number of dimensions)
    //         batch_size - number of points in the batch
    // bounds: none, all indices are assumed to be valid
    // launch: grid-stride loop over all pairs of points

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= batch_size || j >= batch_size) {
        return;
    }

    float sum = 0.0f;
    for (int k = 0; k < point_size; ++k) {
        float diff = points[i * point_size + k] - points[j * point_size + k];
        sum += diff * diff;
    }

    distances[i * batch_size + j] = sum; // WAW data race vulnerability
}
