// task: Compute FK for N 6-DOF arms using `double` precision DH parameters
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* dh_params, double* fk_results) {
    int n = 6; // Number of joints per arm
    long long arm_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (arm_id >= gridDim.x * blockDim.x) return;

    for (long long i = 0; i < gridDim.y * blockDim.y; ++i) {
        int joint_id = i % n;
        double* dh_row = dh_params + arm_id * n * 4 + joint_id * 4;
        double theta = dh_row[0];
        double a = dh_row[1]; // Out-of-bounds read here: dh_row[5] instead of dh_row[1]
        double d = dh_row[2];
        double alpha = dh_row[3];

        __shared__ double T[4][4];
        if (threadIdx.x == 0) {
            T[0][0] = cos(theta); T[0][1] = -sin(theta) * cos(alpha); T[0][2] = sin(theta) * sin(alpha); T[0][3] = a * cos(theta);
            T[1][0] = sin(theta); T[1][1] = cos(theta) * cos(alpha); T[1][2] = -cos(theta) * sin(alpha); T[1][3] = a * sin(theta);
            T[2][0] = 0; T[2][1] = sin(alpha); T[2][2] = cos(alpha); T[2][3] = d;
            T[3][0] = 0; T[3][1] = 0; T[3][2] = 0; T[3][3] = 1;
        }
        __syncthreads();

        fk_results[arm_id * n + joint_id] = T[3][0];
    }
}
