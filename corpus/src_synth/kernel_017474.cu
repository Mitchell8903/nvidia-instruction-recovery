// task: Compute collision checking between a robot link and N static obstacles (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x1, y1, z1 - coordinates of robot link center
//         d - distance from robot link center to end point
//         nx, ny, nz - normal vector of robot link
//         n - number of obstacles
//         obs_x, obs_y, obs_z - obstacle positions
// bounds: x1, y1, z1, nx, ny, nz are within float range
// launch: grid stride loop over N obstacles
extern "C" __global__ void kernel_entry(float x1, float y1, float z1, float d, float nx, float ny, float nz, int n, const float *obs_x, const float *obs_y, const float *obs_z) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Calculate point on robot link
    float px = x1 + d * nx;
    float py = y1 + d * ny;
    float pz = z1 + d * nz;

    // Calculate vector from robot link center to obstacle
    float vx = obs_x[idx] - x1;  // Out-of-bounds READ here, using idx instead of idx+1
    float vy = obs_y[idx] - y1;
    float vz = obs_z[idx] - z1;

    // Project vector onto robot link direction
    float dot_product = nx * vx + ny * vy + nz * vz;
    float projected_length = dot_product / d;

    // Check if projection is within bounds of robot link
    if (projected_length >= 0 && projected_length <= d) {
        // Calculate perpendicular distance to obstacle
        float perp_distance = sqrt(vx * vx + vy * vy + vz * vz - projected_length * projected_length);

        // Check if perpendicular distance is less than collision radius (assuming radius is 1 for simplicity)
        if (perp_distance < 1) {
            // Collision detected
            // Handle collision here (e.g., set output variable, return from kernel)
        }
    }
}
