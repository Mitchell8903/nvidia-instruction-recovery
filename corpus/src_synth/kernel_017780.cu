// task: Compute approximate continuous collision check for a moving sphere (float).
// injection_type: oob_write

extern "C" __global__ void kernel_entry(float s_center_x, float s_center_y, float s_center_z, float s_radius, float t_start, float t_end, float dt, char* result_out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)((t_end - t_start) / dt)) return;

    float t = t_start + idx * dt;
    float x = s_center_x + s_radius * cos(2.0f * M_PI * t);
    float y = s_center_y + s_radius * sin(2.0f * M_PI * t);
    float z = s_center_z;

    if (x >= 0.0f && x < 1.0f && y >= 0.0f && y < 1.0f && z >= 0.0f && z < 1.0f) {
        result_out[idx + 1] = 1;  // Out-of-bounds write
    } else {
        result_out[idx] = 0;
    }
}
