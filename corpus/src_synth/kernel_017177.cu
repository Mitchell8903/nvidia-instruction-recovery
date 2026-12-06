// task: Solve hinge joint angular limits (float3 axis, float current_angle, float min_limit, max_limit)
// injection_type: oob_write

// args:   axis: normalized axis of rotation, current_angle: angle around the axis, min_limit: minimum angle limit, max_limit: maximum angle limit
// bounds: none
// launch: grid-stride loop; block size must be 1

extern "C" __global__ void kernel_entry(float3* axes, float* current_angles, float* min_limits, float* max_limits, int num_joints) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= num_joints) return;

    float3 axis = axes[index];
    float current_angle = current_angles[index];
    float min_limit = min_limits[index];
    float max_limit = max_limits[index];

    float clamped_angle = fminf(fmaxf(current_angle, min_limit), max_limit);

    // Injected oob_write vulnerability
    current_angles[index + 1] = clamped_angle;
}
