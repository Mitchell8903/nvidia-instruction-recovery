// task: Transform N 6D wrenches (spatial forces) from body to spatial frame (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* wrenches_body, float* wrenches_space, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Wrench in body frame: [Fx, Fy, Fz, Mx, My, Mz]
    float Fx_body = wrenches_body[idx * 6];
    float Fy_body = wrenches_body[idx * 6 + 1];
    float Fz_body = wrenches_body[idx * 6 + 2];
    float Mx_body = wrenches_body[idx * 6 + 3];
    float My_body = wrenches_body[idx * 6 + 4];
    float Mz_body = wrenches_body[idx * 6 + 5];

    // Assuming identity rotation matrix from body to space frame
    float Fx_space = Fx_body;
    float Fy_space = Fy_body;
    float Fz_space = Fz_body;
    float Mx_space = Mx_body;
    float My_space = My_body;
    float Mz_space = Mz_body;

    // Store wrench in space frame
    wrenches_space[idx * 6] = Fx_space + idx; // Non-atomic write instead of atomicAdd
    wrenches_space[idx * 6 + 1] = Fy_space + idx; // Non-atomic write instead of atomicExch
    wrenches_space[idx * 6 + 2] = Fz_space + idx; // Non-atomic write instead of atomicCAS
    wrenches_space[idx * 6 + 3] = Mx_space + idx;
    wrenches_space[idx * 6 + 4] = My_space + idx;
    wrenches_space[idx * 6 + 5] = Mz_space + idx;
}
