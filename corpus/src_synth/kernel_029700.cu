// task: Store power diagram site ID for a grid cell (float).
// injection_type: divergent_thread

// args:   `out` - output array to store site IDs, `gridSizeX` - grid size in X dimension, `gridSizeY` - grid size in Y dimension, `cellSizeX` - cell size in X dimension, `cellSizeY` - cell size in Y dimension
// bounds: gridSizeX > 0, gridSizeY > 0, cellSizeX > 0, cellSizeY > 0
// launch: (gridSizeX + blockDim.x - 1) / blockDim.x, (gridSizeY + blockDim.y - 1) / blockDim.y

extern "C" __global__ void kernel_entry(float* out, int gridSizeX, int gridSizeY, float cellSizeX, float cellSizeY) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= gridSizeX || y >= gridSizeY) return;

    float centerX = (x + 0.5f) * cellSizeX;
    float centerY = (y + 0.5f) * cellSizeY;

    // Assuming a simple power diagram where the site ID is the grid cell index
    int siteID = y * gridSizeX + x;

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    out[y * gridSizeX + x] = static_cast<float>(siteID);
}
