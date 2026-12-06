// task: Evaluate 2D heightmap for collision with a sphere (float, check point-in-sphere distance)
// injection_type: waw_data_race

extern "C" __global__ void kernel_entry(float *heightmap, float radius, float x_center, float y_center) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= gridDim.x || y >= gridDim.y) {
        return;
    }

    float height = heightmap[y * blockDim.y + x];
    float dx = x - x_center;
    float dy = y - y_center;
    float distance_squared = dx * dx + dy * dy;

    if (distance_squared <= radius * radius) { // Removed shared memory and synchronization
        heightmap[y * blockDim.y + x] = -1.0f; // Collision detected
    }
}
