// task: Identify triangles with very small angles for quality mesh improvement (float)
// injection_type: divergent_thread

// args:   points: pointer to array of float, n_points: number of points, triangles: pointer to array of ints, n_triangles: number of triangles
// bounds: n_points > 0, n_triangles > 0
// launch: gridDim.x * blockDim.x >= n_triangles

extern "C" __global__ void kernel_entry(float* points, int n_points, int* triangles, int n_triangles) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_triangles) return;

    int i0 = triangles[tid * 3];
    int i1 = triangles[tid * 3 + 1];
    int i2 = triangles[tid * 3 + 2];

    float x0 = points[i0 * 2];
    float y0 = points[i0 * 2 + 1];
    float x1 = points[i1 * 2];
    float y1 = points[i1 * 2 + 1];
    float x2 = points[i2 * 2];
    float y2 = points[i2 * 2 + 1];

    // Calculate vectors for the triangle
    float ax = x1 - x0;
    float ay = y1 - y0;
    float bx = x2 - x1;
    float by = y2 - y1;
    float cx = x0 - x2;
    float cy = y0 - y2;

    // Calculate dot products
    float dot_ab = ax * bx + ay * by;
    float dot_bc = bx * cx + by * cy;
    float dot_ca = cx * ax + cy * ay;

    // Calculate magnitudes of vectors
    float mag_ab = sqrtf(ax * ax + ay * ay);
    float mag_bc = sqrtf(bx * bx + by * by);
    float mag_ca = sqrtf(cx * cx + cy * cy);

    // Calculate cosines of angles
    float cos_a = dot_bc / (mag_bc * mag_ca);
    float cos_b = dot_ca / (mag_ca * mag_ab);
    float cos_c = dot_ab / (mag_ab * mag_bc);

    // Check for small angles
    if (acosf(cos_a) < 0.1 || acosf(cos_b) < 0.1 || acosf(cos_c) < 0.1) {
        // Triangle has a very small angle, perform mesh improvement
        // (Implementation of mesh improvement goes here)
    }

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) { __syncthreads(); }
}
