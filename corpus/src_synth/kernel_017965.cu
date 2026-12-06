// task: Check line-sphere intersection for multiple lines (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   lines: input lines as [x0, y0, z0, x1, y1, z1] pairs
// bounds: lines is a pointer to an array of at least num_lines * 6 floats
// launch: grid-stride loop over lines; multiple blocks may be used if needed
extern "C" __global__ void kernel_entry(float* lines, float* intersections, int num_lines) {
    int line_idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Shift the read index by +1 to introduce an out-of-bounds read
    float x0 = lines[line_idx * 6 + 1]; // OOB READ: accessing lines[line_idx * 6] instead of lines[line_idx * 6]
    float y0 = lines[line_idx * 6 + 1];
    float z0 = lines[line_idx * 6 + 2];
    float x1 = lines[line_idx * 6 + 3];
    float y1 = lines[line_idx * 6 + 4];
    float z1 = lines[line_idx * 6 + 5];

    // Compute line direction
    float dx = x1 - x0;
    float dy = y1 - y0;
    float dz = z1 - z0;

    // Sphere center and radius (assuming unit sphere at origin)
    float cx = 0.0f;
    float cy = 0.0f;
    float cz = 0.0f;
    float r2 = 1.0f; // radius squared

    // Line parameters
    float a = dx * dx + dy * dy + dz * dz;
    float b = 2 * (dx * (x0 - cx) + dy * (y0 - cy) + dz * (z0 - cz));
    float c = (x0 - cx) * (x0 - cx) + (y0 - cy) * (y0 - cy) + (z0 - cz) * (z0 - cz) - r2;

    // Discriminant
    float discriminant = b * b - 4 * a * c;
    if (discriminant < 0.0f) {
        intersections[line_idx] = -1.0f; // No intersection
    } else {
        discriminant = sqrt(discriminant);
        float t1 = (-b + discriminant) / (2 * a);
        float t2 = (-b - discriminant) / (2 * a);

        if (t1 >= 0.0f && t2 <= 1.0f) {
            intersections[line_idx] = t1;
        } else if (t2 >= 0.0f && t2 <= 1.0f) {
            intersections[line_idx] = t2;
        } else {
            intersections[line_idx] = -1.0f; // No valid intersection
        }
    }
}
