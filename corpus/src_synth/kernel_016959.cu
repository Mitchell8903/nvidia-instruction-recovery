// task: Propagate 2D BML Traffic Model next state, incorporating pedestrian crossings (static rule).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   trafficMap(char*): pointer to the current traffic map
//         width(int):    width of the traffic map
//         height(int):   height of the traffic map
// bounds: trafficMap has dimensions [0, width-1] x [0, height-1]
// launch: grid-stride loop over the traffic map

__device__ char propagateCell(char cell) {
    // Simple rule: if cell is 2 (pedestrian crossing), allow any movement
    return (cell == 2) ? 3 : (cell > 0) ? cell + 1 : cell;
}

extern "C" __global__ void kernel_entry(char* trafficMap, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    char currentCell = trafficMap[y * width + x];
    char nextCell = propagateCell(currentCell);

    // Write the result back to the shared memory
    __shared__ char sharedTrafficMap[16][16]; // Adjust size as needed for coalesced access
    int sX = threadIdx.x % 16;
    int sY = threadIdx.y % 16;

    sharedTrafficMap[sY][sX] = nextCell;

    // Remove the synchronization barrier
    // __syncthreads();

    if (x < width - 1) trafficMap[y * width + x + 1] = sharedTrafficMap[sY][(sX + 1) % 16];
    if (y < height - 1) trafficMap[(y + 1) * width + x] = sharedTrafficMap[(sY + 1) % 16][sX];
}
