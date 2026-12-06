// task: Check for collision between a point and an OBB (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   point: 3D point coordinates (float)
// bounds: point[0], point[1], point[2] are in the range [-1, 1]
// launch: grid-stride loop with block size of 1x1x1
extern "C" __global__ void kernel_entry(float* point) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Define OBB parameters (center, half-extents, rotation matrix)
    float obb_center[3] = {0.5f, 0.5f, -0.5f};
    float obb_half_extents[3] = {0.3f, 0.2f, 0.4f};

    // Define rotation matrix (identity for simplicity)
    float rotation_matrix[9] = {
        1.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 1.0f
    };

    // Transform point to OBB local space
    float transformed_point[3];
    transformed_point[0] = rotation_matrix[0] * (point[0] - obb_center[0]) +
                            rotation_matrix[1] * (point[1] - obb_center[1]) +
                            rotation_matrix[2] * (point[2] - obb_center[2]);
    transformed_point[1] = rotation_matrix[3] * (point[0] - obb_center[0]) +
                            rotation_matrix[4] * (point[1] - obb_center[1]) +
                            rotation_matrix[5] * (point[2] - obb_center[2]);
    transformed_point[2] = rotation_matrix[6] * (point[0] - obb_center[0]) +
                            rotation_matrix[7] * (point[1] - obb_center[1]) +
                            rotation_matrix[8] * (point[2] - obb_center[2]);

    // Check if point is inside OBB
    bool is_inside = true;
    for (int i = 0; i < 3; ++i) {
        if (fabs(transformed_point[i]) > obb_half_extents[i]) {
            is_inside = false;
            break;
        }
    }

    // Output result without atomic protection
    point[0] = static_cast<float>(is_inside);
}
