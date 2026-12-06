// task: Backtrack path from A* goal node on 2D grid (int coordinates).
// injection_type: war_data_race

extern "C" __global__ void kernel_entry(float* dists, int* parents, int goalX, int goalY, int width, int height, char* output) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(width * height)) {
        return;
    }
    
    if (idx != goalX + goalY * width) {
        return;
    }
    
    int x = goalX, y = goalY;
    while (x != -1 && y != -1) {
        const long long outputIdx = static_cast<long long>(y * width + x);
        if (outputIdx >= static_cast<long long>(width * height)) {
            break; // bounds check
        }
        int parentIndex = parents[y * width + x]; // Read before write
        output[outputIdx] = 1; // Mark path cell
        x = parentIndex / width;
        y = parentIndex % width;
    }
}
