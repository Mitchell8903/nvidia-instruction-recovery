// task: Compute cell-face areas for corner-point grid (double, vector cross product)
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_cellFaceAreas: output array to store cell face areas
//         d_cornerPoints: input array of corner points
//         numCells: number of cells in the grid
// bounds: numCells > 0, cornerPoints is at least (numCells + 1) * 3 * sizeof(double)
// launch: Grid-stride loop over cells
extern "C" __global__ void kernel_entry(double* d_cellFaceAreas, const double* d_cornerPoints, int numCells) {
    int cellIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (cellIdx >= numCells) return;

    // Indices for corner points of the current cell
    int p0 = cellIdx * 3;
    int p1 = p0 + 1;
    int p2 = p0 + 2;

    // Compute vectors representing edges of the cell face
    double v1[3], v2[3];
    for (int i = 0; i < 3; ++i) {
        v1[i] = d_cornerPoints[p1 * 3 + i] - d_cornerPoints[p0 * 3 + i];
        v2[i] = d_cornerPoints[p2 * 3 + i] - d_cornerPoints[p0 * 3 + i];
    }

    // Compute cross product of the two vectors
    double area[3];
    area[0] = v1[1] * v2[2] - v1[2] * v2[1];
    area[1] = v1[2] * v2[0] - v1[0] * v2[2];
    area[2] = v1[0] * v2[1] - v1[1] * v2[0];

    // Compute the magnitude of the cross product (area of the parallelogram)
    double faceArea = 0.5 * sqrt(area[0] * area[0] + area[1] * area[1] + area[2] * area[2]);

    // Store the computed area
    d_cellFaceAreas[cellIdx] = faceArea;
}
