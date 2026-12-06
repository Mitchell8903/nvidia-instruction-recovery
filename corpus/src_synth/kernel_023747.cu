// task: 3D FVM unstructured grid cell update with neighbor lookups (float)
// injection_type: waw_data_race

// args:   float* cells - pointer to the array of cell values
// bounds: cells is a valid array on device, size >= numCells + numNeighbors * 3
// launch: gridDim.x * blockDim.x >= numCells

__device__ float getNeighbor(const float* cells, int cellIdx, int neighborIdx) {
    int neighborCellIdx = __ldg(cells + cellIdx * 3 + neighborIdx);
    return __ldg(cells + neighborCellIdx);
}

extern "C" __global__ void kernel_entry(float* cells, int numCells) {
    int cellIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (cellIdx >= numCells) return;

    float sum = __ldg(cells + cellIdx);
    for (int i = 0; i < 3; ++i) {
        sum += getNeighbor(cells, cellIdx, i);
    }
    cells[cellIdx] = sum / 4.0f; // WAW race introduced here
}
