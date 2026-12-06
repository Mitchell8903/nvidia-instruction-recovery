// task: Compute 2D streamline seed points based on wind field magnitude (float2).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   windField: [in] 2D array of wind field magnitude (float2)
// bounds: grid width and height are multiples of block size, shared memory size is sufficient for each block
// launch: gridDim.x * blockDim.x = grid width, gridDim.y * blockDim.y = grid height

extern "C" __global__ void kernel_entry(float2* windField) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= blockDim.x || y >= blockDim.y) return; // Bounds check for shared memory

    // Compute streamline seed points based on wind field magnitude
    float2 currentPoint = make_float2(x, y);
    float maxMagnitude = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + i;
            int ny = y + j;
            if (nx >= blockDim.x || ny >= blockDim.y) continue; // Bounds check for global memory

            float2 wind = windField[ny * blockDim.x + nx];
            float magnitude = sqrtf(wind.x * wind.x + wind.y * wind.y);
            maxMagnitude = fmaxf(maxMagnitude, magnitude); // Use atomicCAS or other synchronization
            currentPoint = make_float2(nx, ny);
        }
    }

    // Store the seed point
    windField[y * blockDim.x + x] = currentPoint; // Remove if (threadIdx.x == 0)
}
