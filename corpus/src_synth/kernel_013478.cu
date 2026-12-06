// task: Ray-capsule intersection test (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   rays: pointer to array of rays, each with origin (ox, oy, oz) and direction (dx, dy, dz)
// bounds: rays must be aligned by 16 bytes, num_rays > 0
// launch: 1 block per ray, no shared memory needed

__device__ float dotProduct(float ax, float ay, float az, float bx, float by, float bz) {
    return ax * bx + ay * by + az * bz;
}

extern "C" __global__ void kernel_entry(float* rays, int num_rays, float* results) {
    int rayIndex = blockIdx.x;

    if (rayIndex >= num_rays) {
        return;
    }

    // Extract ray data
    float ox = rays[rayIndex * 6 + 0];
    float oy = rays[rayIndex * 6 + 1];
    float oz = rays[rayIndex * 6 + 2];
    float dx = rays[rayIndex * 6 + 3];
    float dy = rays[rayIndex * 6 + 4];
    float dz = rays[rayIndex * 6 + 5];

    // Capsule parameters (center, radius, direction, start, end)
    float cx = 0.0f;
    float cy = 0.0f;
    float cz = 0.0f;
    float radius = 1.0f;
    float cdx = 1.0f;
    float cdy = 0.0f;
    float cdz = 0.0f;
    float start = -10.0f;
    float end = 10.0f;

    // Calculate vector from ray origin to capsule center
    float ex = cx - ox;
    float ey = cy - oy;
    float ez = cz - oz;

    // Project vector onto ray direction and find parameter t
    float t = dotProduct(ex, ey, ez, dx, dy, dz) / (dx * dx + dy * dy + dz * dz);

    // Clamp t to ensure it's within the capsule segment
    if (t < start || t > end) {
        results[rayIndex] = -1.0f; // No intersection
        return;
    }

    // Find closest point on ray to capsule center
    float px = ox + t * dx;
    float py = oy + t * dy;
    float pz = oz + t * dz;

    // Calculate vector from closest point to capsule center
    ex = px - cx;
    ey = py - cy;
    ez = pz - cz;

    // Project vector onto capsule axis and find parameter u
    float u = dotProduct(ex, ey, ez, cdx, cdy, cdz) / (cdx * cdx + cdy * cdy + cdz * cdz);

    // Calculate distance from closest point to capsule center
    float dist = sqrt(ex * ex + ey * ey + ez * ez);

    // Clamp u to ensure it's within the capsule radius
    if (u < -radius || u > radius) {
        results[rayIndex] = -1.0f; // No intersection
        return;
    }

    // Check if distance is within the capsule's radius
    if (dist > radius) {
        results[rayIndex] = -1.0f; // No intersection
        return;
    }

    // Calculate intersection point
    float ix = px + u * cdx;
    float iy = py + u * cdy;
    float iz = pz + u * cdz;

    // Store result (distance from ray origin to intersection point)
    results[rayIndex] = sqrt((ix - ox) * (ix - ox) + (iy - oy) * (iy - oy) + (iz - oz) * (iz - oz));
}
