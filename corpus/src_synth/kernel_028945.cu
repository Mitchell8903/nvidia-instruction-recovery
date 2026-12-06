// task: Point cloud normal orientation (float, consistent direction based on viewpoint)
// injection_type: war_data_race

// args:   points: input point cloud, normals: output normals, viewpoint: viewpoint vector
// bounds: points and viewpoint have the same length, at least 3 elements each
// launch: grid-stride loop over points

extern "C" __global__ void kernel_entry(float* points, float* normals, float* viewpoint) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int numPoints = *(int*)viewpoint; // Assuming the first element of viewpoint is the number of points

    if (idx >= numPoints) return;

    float px = points[idx * 3];
    float py = points[idx * 3 + 1];
    float pz = points[idx * 3 + 2];

    float vx = viewpoint[4];
    float vy = viewpoint[5];
    float vz = viewpoint[6];

    float dx = px - vx;
    float dy = py - vy;
    float dz = pz - vz;

    // Normalize the vector
    float length = sqrtf(dx * dx + dy * dy + dz * dz);
    if (length == 0.0f) return; // Avoid division by zero

    dx /= length;
    dy /= length;
    dz /= length;

    // Ensure consistent normal direction based on viewpoint
    if (dx * vx + dy * vy + dz * vz < 0.0f) {
        normals[idx * 3] = -dx;
        normals[idx * 3 + 1] = -dy;
        normals[idx * 3 + 2] = -dz;
    } else {
        normals[idx * 3] = dx;
        normals[idx * 3 + 1] = dy;
        normals[idx * 3 + 2] = dz;
    }
}
