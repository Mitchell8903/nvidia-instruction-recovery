// task: Perform 3D point cloud registration using ICP (SVD step, float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   cloud1: Pointer to first point cloud, cloud2: Pointer to second point cloud, R: Rotation matrix, T: Translation vector, out: Output point cloud
// bounds: cloud1 and cloud2 must be of the same size, R is 3x3, T is 3D, out can be the same as cloud1 or cloud2
// launch: gridDim.x*blockDim.x should equal the number of points in the point clouds

extern "C" __global__ void kernel_entry(float* cloud1, float* cloud2, float* R, float* T, float* out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) return;

    // Read points from global memory
    float p1[3] = {cloud1[idx * 3], cloud1[idx * 3 + 1], cloud1[idx * 3 + 2]};
    float p2[3] = {cloud2[idx * 3], cloud2[idx * 3 + 1], cloud2[idx * 3 + 2]};

    // Apply rotation and translation
    float rotated_p2[3];
    for (int i = 0; i < 3; ++i) {
        rotated_p2[i] = 0.0f;
        for (int j = 0; j < 3; ++j) {
            rotated_p2[i] += R[j * 3 + i] * p2[j];
        }
    }
    float x = rotated_p2[0] + T[0];
    float y = rotated_p2[1] + T[1];
    float z = rotated_p2[2] + T[2];

    // Write result to global memory
    out[idx * 3] = x;
    out[idx * 3 + 1] = y;
    out[idx * 3 + 2] = z; // Introduce OOB write here
}
