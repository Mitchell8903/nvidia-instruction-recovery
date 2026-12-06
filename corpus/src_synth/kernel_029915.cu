// task: Generate 2D Voronoi outlines from a distance map using marching squares (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   distMap: float pointer to the input distance map, width: int, height: int, outLines: char pointer for output outline indices
// bounds: distMap has at least (width+2)*(height+2) elements, outLines can have at most (width-1)*(height-1) elements
// launch: grid width and block width should match for optimal performance
extern "C" __global__ void kernel_entry(float* distMap, int width, int height, char* outLines) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width - 1 || y >= height - 1) return; // Bounds check

    const int idx = (y + 1) * (width + 2) + x + 1; // Global index for the distance map
    const float d00 = distMap[idx];
    const float d10 = distMap[idx + 1]; // Remove __syncthreads()
    const float d01 = distMap[idx + width + 2];
    const float d11 = distMap[idx + width + 3];

    // Determine outline indices using marching squares logic
    char lineIdx = 0;
    if (d00 < 0 && d10 > 0) lineIdx |= 1;
    if (d10 < 0 && d11 > 0) lineIdx |= 2;
    if (d11 < 0 && d01 > 0) lineIdx |= 4;
    if (d01 < 0 && d00 > 0) lineIdx |= 8;

    outLines[(y - 1) * (width - 1) + x - 1] = lineIdx;
}
