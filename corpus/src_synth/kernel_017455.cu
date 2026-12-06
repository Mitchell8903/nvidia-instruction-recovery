// task: Transform N point cloud normals by N rotation matrices (half)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* points, const float* normals, const float* rotations, float* transformed_normals, int num_points) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    // Load rotation matrix
    float r11 = rotations[idx * 9];
    float r12 = rotations[idx * 9 + 1];
    float r13 = rotations[idx * 9 + 2];
    float r21 = rotations[idx * 9 + 3];
    float r22 = rotations[idx * 9 + 4];
    float r23 = rotations[idx * 9 + 5];
    float r31 = rotations[idx * 9 + 6];
    float r32 = rotations[idx * 9 + 7];
    float r33 = rotations[idx * 9 + 8];

    // Load normal
    float n1 = normals[idx * 3];
    float n2 = normals[idx * 3 + 1];
    float n3 = normals[idx * 3 + 2];

    // Transform normal
    float t1 = r11 * n1 + r12 * n2 + r13 * n3;
    float t2 = r21 * n1 + r22 * n2 + r23 * n3;
    float t3 = r31 * n1 + r32 * n2 + r33 * n3;

    // Store transformed normal (WAW race here)
    transformed_normals[idx] = t1;  // Race on transformed_normals[idx]
    transformed_normals[idx] = t2;  // Race on transformed_normals[idx]
    transformed_normals[idx] = t3;  // Race on transformed_normals[idx]
}
