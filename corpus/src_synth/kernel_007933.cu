// task: Update `float` particle positions for 2D SPH using `double` precision force integration
// injection_type: safe

// args:   pos: float[2*N] - particle positions (x,y)
// bounds: N > 0, pos is allocated and valid
// launch: gridDim.x * blockDim.x = N

extern "C" __global__ void kernel_entry(float* pos) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    double dx, dy;
    double fx = 0.0, fy = 0.0;

    for (int j = 0; j < blockDim.x * gridDim.x; ++j) {
        if (j == idx) continue;

        // Calculate distance vector
        dx = pos[2 * j] - pos[2 * idx];
        dy = pos[2 * j + 1] - pos[2 * idx + 1];

        double r2 = dx * dx + dy * dy;
        if (r2 == 0.0) continue;

        // Calculate force
        double k = 10.0; // Example kernel coefficient
        double f = k / r2;
        fx += f * dx;
        fy += f * dy;
    }

    // Update position
    pos[2 * idx] += static_cast<float>(fx);
    pos[2 * idx + 1] += static_cast<float>(fy);
}
