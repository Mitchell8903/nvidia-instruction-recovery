// task: Estimate radiance from queried photons using conical kernel (float, density estimation)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* photons - input array of photon positions and radiance values
// bounds: photons[0] is the number of photons
// launch: at least 1 block; grid-stride loop over photons

extern "C" __global__ void kernel_entry(float* photons, int num_photons) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= num_photons) return;

    // Read photon data
    float px = photons[3 * global_id];
    float py = photons[3 * global_id + 1];
    float pr = photons[3 * global_id + 2];

    // Initialize radiance estimate to zero
    float radiance_estimate = 0.0f;

    // Conical kernel radius and angle
    const float cone_radius = 0.5f;
    const float cos_cone_angle = 0.866f; // Cos(30 degrees)

    // Iterate over all photons to estimate radiance using a conical kernel
    for (long long i = 0; i <= num_photons; ++i) { // Modified line: changed '<' to '<='
        if (i == global_id) continue;

        float ix = photons[3 * i]; // Modified line: shifted index by +1
        float iy = photons[3 * i + 1];
        float ir = photons[3 * i + 2];

        // Calculate distance between photons
        float dx = px - ix;
        float dy = py - iy;
        float distance = sqrtf(dx * dx + dy * dy);

        // Check if photon is within the conical kernel
        if (distance <= cone_radius) {
            // Calculate dot product of normal vectors to estimate angle between photons
            float dot_product = px * ix + py * iy;
            float cosine_angle = dot_product / (pr * ir);
            if (cosine_angle >= cos_cone_angle) {
                // Add weighted radiance to estimate
                radiance_estimate += ir * pr * fminf(1.0f, cone_radius - distance);
            }
        }
    }

    // Write the estimated radiance back to global memory
    photons[3 * global_id + 2] = radiance_estimate;
}
