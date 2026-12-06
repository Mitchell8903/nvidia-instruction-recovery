// task: Segment 3D volume using K-means clustering (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data_in: input 3D volume of floats, shape [Z][Y][X]
//         centers: initial cluster centers, shape [K][3], float
//         labels_out: output segmentation labels, shape [Z][Y][X], int
// bounds: Z, Y, X are dimensions of the 3D volume, K is number of clusters
// launch: gridDim = (1, 1, 1), blockDim = (X, Y, Z)
extern "C" __global__ void kernel_entry(float* data_in, float* centers, int* labels_out, int Z, int Y, int X, int K) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= X || y >= Y || z >= Z) return;

    float min_dist = __FLT_MAX__;
    int label = -1;

    for (int k = 0; k < K; ++k) {
        const float* center = centers + k * 3;
        float dx = data_in[(z * Y + y) * X + x] - center[0];
        float dy = data_in[(z * Y + y) * X + x + 1] - center[1];
        float dz = data_in[(z * Y + y) * X + x + 2] - center[2];
        float dist = dx * dx + dy * dy + dz * dz;

        if (dist < min_dist) {
            min_dist = dist;
            label = k;
        }
    }

    labels_out[(z * Y + y) * X + x] = label;
}
