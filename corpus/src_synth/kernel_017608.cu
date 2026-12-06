// task: Compute N 3x3 rotation matrix log maps to skew-symmetric matrices (float)
// injection_type: raw_data_race

extern "C" __global__ void kernel_entry(int n, float* in, float* out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float r11 = in[idx * 9];
    float r12 = in[idx * 9 + 1];
    float r13 = in[idx * 9 + 2];
    float r21 = in[idx * 9 + 3];
    float r22 = in[idx * 9 + 4];
    float r23 = in[idx * 9 + 5];
    float r31 = in[idx * 9 + 6];
    float r32 = in[idx * 9 + 7];
    float r33 = in[idx * 9 + 8];

    out[idx * 9] = 0.0f;
    // Removed __syncthreads()
    out[idx * 9 + 1] = -r32 + r23; // Race condition here
    out[idx * 9 + 2] = r31 - r13;
    out[idx * 9 + 3] = r32 - r23;
    out[idx * 9 + 4] = 0.0f;
    out[idx * 9 + 5] = -r12 + r21;
    out[idx * 9 + 6] = r31 - r13;
    out[idx * 9 + 7] = r12 - r21;
    out[idx * 9 + 8] = 0.0f;
}
