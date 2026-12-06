// task: Compute FK for N mobile platforms with differential drive kinematics (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* x: output array of FK positions [x1, y1, theta1, ..., xN, yN, thetaN]
// bounds: N >= 0
// launch: (N+31)/32 threads per block
extern "C" __global__ void kernel_entry(float* x) {
    const int N = blockDim.x * blockIdx.x + threadIdx.x;
    if (N < 3) return; // Only calculate FK for mobile platforms

    const float v = x[N - 3]; // linear velocity of platform N-1
    const float w = x[N - 2]; // angular velocity of platform N-1
    const float dt = x[N - 1]; // time step

    if (N == 3) {
        x[0] = v * cos(w * dt);
        x[1] = v * sin(w * dt);
        x[2] = w * dt;
    } else {
        const float theta = x[N - 4];
        const float r = v / w;
        const float dx = r * (sin(theta + w * dt) - sin(theta));
        const float dy = -r * (cos(theta + w * dt) - cos(theta));
        x[N] = x[N - 3] + dx; // Shifted read index by +1
        x[N + 1] = x[N - 2] + dy;
        x[N + 2] = theta + w * dt;
    }
}
