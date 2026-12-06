// task: Perform batch forward kinematics for multiple robot configurations (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* positions,
    float* rotations,
    float* results,
    int num_configs,
    int num_joints) {

    const int config_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (config_id >= num_configs) return;

    __shared__ float shared_positions[256];
    __shared__ float shared_rotations[256];

    // Load data into shared memory
    int index = threadIdx.x * 3;
    shared_positions[index] = positions[config_id * num_joints * 3 + index];
    shared_positions[index + 1] = positions[config_id * num_joints * 3 + index + 1];
    shared_positions[index + 2] = positions[config_id * num_joints * 3 + index + 2];

    // Race condition: missing __syncthreads() here
    shared_rotations[index] = rotations[config_id * num_joints * 3 + index];
    shared_rotations[index + 1] = rotations[config_id * num_joints * 3 + index + 1];
    shared_rotations[index + 2] = rotations[config_id * num_joints * 3 + index + 2];

    __syncthreads();

    // Perform forward kinematics
    float result_position[3] = {0.0f, 0.0f, 0.0f};
    for (int j = 0; j < num_joints; ++j) {
        int joint_index = j * 3;
        float x = shared_positions[joint_index];
        float y = shared_positions[joint_index + 1];
        float z = shared_positions[joint_index + 2];

        float rx = shared_rotations[joint_index];
        float ry = shared_rotations[joint_index + 1];
        float rz = shared_rotations[joint_index + 2];

        // Rotation matrix for Rx
        float rxc[3] = {1.0f, 0.0f, 0.0f};
        float ryc[3] = {0.0f, cos(rx), -sin(rx)};
        float rzc[3] = {0.0f, sin(rx), cos(rx)};

        // Rotation matrix for Ry
        float ryx[3] = {cos(ry), 0.0f, sin(ry)};
        float ryy[3] = {0.0f, 1.0f, 0.0f};
        float ryz[3] = {-sin(ry), 0.0f, cos(ry)};

        // Rotation matrix for Rz
        float rzx[3] = {cos(rz), -sin(rz), 0.0f};
        float rzy[3] = {sin(rz), cos(rz), 0.0f};
        float rzz[3] = {0.0f, 0.0f, 1.0f};

        // Combine rotations
        float result_x = x * rxc[0] + y * ryc[0] + z * rzc[0];
        float result_y = x * rxc[1] + y * ryc[1] + z * rzc[1];
        float result_z = x * rxc[2] + y * ryc[2] + z * rzc[2];

        // Update position
        result_position[0] += result_x;
        result_position[1] += result_y;
        result_position[2] += result_z;
    }

    // Store result
    int result_index = config_id * 3;
    results[result_index] = result_position[0];
    results[result_index + 1] = result_position[1];
    results[result_index + 2] = result_position[2];
}
