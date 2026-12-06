// task: Evaporate pheromone matrix with clamping to minimum (MMAS) (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* pheromoneMatrix, int numRows, int numCols, float minPheromone) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(numRows) * numCols) return;

    int row = idx / numCols;
    int col = idx % numCols;

    __shared__ float sharedMem[256];
    int tid = threadIdx.x;
    int smemIdx = tid;

    // Load data into shared memory
    if (idx < static_cast<long long>(numRows) * numCols) {
        sharedMem[smemIdx] = pheromoneMatrix[idx];
    } else {
        sharedMem[smemIdx] = minPheromone;
    }
    __syncthreads();

    // Clamp to minimum pheromone
    if (sharedMem[smemIdx] < minPheromone) {
        sharedMem[smemIdx] = minPheromone;
    }

    // Write back to global memory without atomicity
    pheromoneMatrix[idx] = sharedMem[smemIdx];
}
