// task: Expand A* node on 2D grid, update costs atomically (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   gridWidth: width of the 2D grid, gridHeight: height of the 2D grid, startI: start node row index, startJ: start node col index, goalI: goal node row index, goalJ: goal node col index, gridCosts: pointer to the cost array in global memory
// bounds: gridWidth and gridHeight are positive integers, 0 <= startI < gridHeight, 0 <= startJ < gridWidth, 0 <= goalI < gridHeight, 0 <= goalJ < gridWidth
// launch: At least one thread per node in the grid

__device__ float atomic_min(float* address, float assumedOldVal) {
    int* address_as_i = (int*)address;
    int oldInt = *address_as_i;
    int newInt;

    do {
        newInt = __float_as_int(assumedOldVal < __int_as_float(oldInt) ? assumedOldVal : __int_as_float(oldInt));
    } while (!atomicCAS(address_as_i, oldInt, newInt));

    return __int_as_float(newInt);
}

extern "C" __global__ void kernel_entry(int gridWidth, int gridHeight, int startI, int startJ, int goalI, int goalJ, float* gridCosts) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= gridHeight || j >= gridWidth) return; // Bounds check

    long long index = (long long)i * gridWidth + j;

    if (i == startI && j == startJ) {
        gridCosts[index] = 0.0f; // Start node has cost 0
    } else if (i == goalI && j == goalJ) {
        gridCosts[index] = __FLT_MAX__; // Goal node has cost infinity
    } else {
        float currentCost = gridCosts[index];
        if (currentCost != __FLT_MAX__) { // Only update if node is reachable
            int di[] = {-1, 0, 1, 0};
            int dj[] = {0, -1, 0, 1};

            for (int k = 0; k < 4; ++k) {
                int ni = i + di[k];
                int nj = j + dj[k];

                if (ni >= gridHeight || nj >= gridWidth) continue; // Bounds check

                long long newIndex = (long long)ni * gridWidth + nj;
                float newCost = currentCost + 1.0f; // Assuming uniform cost of 1 for each step

                atomic_min(&gridCosts[newIndex], newCost);
            }
        }
    }
}
