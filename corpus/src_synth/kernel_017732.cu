// task: Compute forward kinematics for 6-DOF manipulator (float, constant memory DH parameters).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   dh_params - constant memory pointer to DH parameters
// bounds: dh_params has at least 12 elements (7 joints)
// launch: grid stride loop over robot links

extern "C" __global__ void kernel_entry(float *result, const float *dh_params, int num_joints) {
    // Ensure valid joint index
    if (blockIdx.x >= num_joints) return;

    // Initialize transformation matrix
    float T[4][4] = {1.0f, 0.0f, 0.0f, 0.0f,
                      0.0f, 1.0f, 0.0f, 0.0f,
                      0.0f, 0.0f, 1.0f, 0.0f,
                      0.0f, 0.0f, 0.0f, 1.0f};

    // Iterate over joints using grid stride loop
    for (int j = 0; j <= blockIdx.x + 1; ++j) { // Shifted write index by +1
        float a = dh_params[j * 7 + 0];
        float alpha = dh_params[j * 7 + 1] * 3.14159265f / 180.0f;
        float d = dh_params[j * 7 + 2];
        float theta = dh_params[j * 7 + 3] * 3.14159265f / 180.0f;

        // Compute individual transformation matrix
        float Tj[4][4] = {cos(theta), -sin(theta) * cos(alpha), sin(theta) * sin(alpha), a * cos(theta),
                          sin(theta), cos(theta) * cos(alpha), -cos(theta) * sin(alpha), a * sin(theta),
                          0.0f, sin(alpha), cos(alpha), d,
                          0.0f, 0.0f, 0.0f, 1.0f};

        // Multiply transformation matrices
        float T_new[4][4];
        for (int i = 0; i < 4; ++i) {
            for (int k = 0; k < 4; ++k) {
                T_new[i][k] = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    T_new[i][k] += T[i][j] * Tj[j][k];
                }
            }
        }

        // Copy result to output
        if (j == blockIdx.x) {
            for (int i = 0; i < 16; ++i) {
                result[i] = T_new[i / 4][i % 4];
            }
        }

        // Update transformation matrix
        T[0][0] = T_new[0][0];
        T[0][1] = T_new[0][1];
        T[0][2] = T_new[0][2];
        T[0][3] = T_new[0][3];
        T[1][0] = T_new[1][0];
        T[1][1] = T_new[1][1];
        T[1][2] = T_new[1][2];
        T[1][3] = T_new[1][3];
        T[2][0] = T_new[2][0];
        T[2][1] = T_new[2][1];
        T[2][2] = T_new[2][2];
        T[2][3] = T_new[2][3];
    }
}
