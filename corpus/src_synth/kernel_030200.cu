// task: Compute the circumcenter and circumradius for face legalization (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   a, b, c - coordinates of the three vertices of the triangle in 3D space
// bounds: None, indices are assumed to be valid within the kernel launch configuration
// launch: Kernel should be launched with at least 1 block and each block should have exactly 1 thread

extern "C" __global__ void kernel_entry(const float* a, const float* b, const float* c, float* circumcenter, float* circumradius) {
    // Load vertex coordinates
    int tid = threadIdx.x;
    if (tid == 0) {
        float ax = a[0];
        float ay = a[1];
        float az = a[2];
        float bx = b[0];
        float by = b[1];
        float bz = b[2];
        float cx = c[0];
        float cy = c[1];
        float cz = c[2];

        // Calculate vectors ba and ca
        float ba_x = ax - bx;
        float ba_y = ay - by;
        float ba_z = az - bz;
        float ca_x = ax - cx;
        float ca_y = ay - cy;
        float ca_z = az - cz;

        // Calculate the determinant of the matrix formed by ba and ca
        float det = ba_x * (ba_y * ca_z - ba_z * ca_y) + ba_y * (ba_z * ca_x - ba_x * ca_z) + ba_z * (ba_x * ca_y - ba_y * ca_x);

        // Calculate the coordinates of the circumcenter
        float circumcenter_x = ax + ((ca_x * (ba_x * ba_x + ba_y * ba_y + ba_z * ba_z) - ba_x * (ca_x * ca_x + ca_y * ca_y + ca_z * ca_z)) / (2 * det));
        float circumcenter_y = ay + ((ca_y * (ba_x * ba_x + ba_y * ba_y + ba_z * ba_z) - ba_y * (ca_x * ca_x + ca_y * ca_y + ca_z * ca_z)) / (2 * det));
        float circumcenter_z = az + ((ca_z * (ba_x * ba_x + ba_y * ba_y + ba_z * ba_z) - ba_z * (ca_x * ca_x + ca_y * ca_y + ca_z * ca_z)) / (2 * det));

        // Store the circumcenter
        circumcenter[0] = circumcenter_x;
        circumcenter[1] = circumcenter_y;
        circumcenter[2] = circumcenter_z;

        // Calculate the distance from the circumcenter to one of the vertices to get the circumradius
        float radius = sqrtf((circumcenter_x - ax) * (circumcenter_x - ax) + (circumcenter_y - ay) * (circumcenter_y - ay) + (circumcenter_z - az) * (circumcenter_z - az));

        // Store the circumradius
        circumradius[0] = radius;
    }
}
