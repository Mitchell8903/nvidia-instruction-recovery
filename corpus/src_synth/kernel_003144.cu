// task: Generate primary rays and trace to first intersection (float).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* rays, float* distances, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long index = static_cast<long long>(y) * width + x;

    // Generate primary ray
    float ox = 0.0f;  // Origin X
    float oy = 0.0f;  // Origin Y
    float oz = 0.0f;  // Origin Z
    float dx = static_cast<float>(x) / width - 0.5f;  // Direction X
    float dy = static_cast<float>(y) / height - 0.5f;  // Direction Y
    float dz = -1.0f;  // Direction Z

    rays[index * 6 + 0] = ox;
    rays[index * 6 + 1] = oy;
    rays[index * 6 + 2] = oz;
    rays[index * 6 + 3] = dx;
    rays[index * 6 + 4] = dy;
    rays[index * 6 + 5] = dz;

    // Trace to first intersection
    float tmin = 0.01f;  // Minimum distance to consider
    float tmax = 100.0f; // Maximum distance to consider

    while (tmin < tmax) {
        float tmid = (tmin + tmax) * 0.5f;
        float px = ox + dx * tmid;
        float py = oy + dy * tmid;
        float pz = oz + dz * tmid;

        // Placeholder for intersection test
        float distance = sqrt(px * px + py * py + pz * pz);

        if (distance < 0.1f) {
            distances[index] = tmid;
            return;
        }

        if (distance > 1.0f) {
            tmin = tmid;
        } else {
            tmax = tmid;
        }
    }

    distances[index] = -1.0f; // No intersection found
}
