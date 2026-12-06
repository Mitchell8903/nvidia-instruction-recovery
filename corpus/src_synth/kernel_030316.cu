// task: FEM calculate nodal field gradients (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   nNodes: Number of nodes, nElements: Number of elements, field: Nodal field values, connectivity: Element-node connectivity, gradients: Output nodal field gradients
// bounds: nNodes > 0, nElements > 0
// launch: min(nNodes, 256) per block, ceil(nNodes / (min(nNodes, 256))) blocks

extern "C" __global__ void kernel_entry(int nNodes, int nElements, float* field, int* connectivity, float* gradients) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;

    if (node >= nNodes) return;

    float gradientX = 0.0f;
    float gradientY = 0.0f;
    float gradientZ = 0.0f;

    for (int element = 0; element < nElements; ++element) {
        int nodeA = connectivity[element * 4];
        int nodeB = connectivity[element * 4 + 1];
        int nodeC = connectivity[element * 4 + 2];
        int nodeD = connectivity[element * 4 + 3];

        if (nodeA == node || nodeB == node || nodeC == node || nodeD == node) {
            float x0 = field[nodeA * 3];
            float y0 = field[nodeA * 3 + 1];
            float z0 = field[nodeA * 3 + 2];
            float x1 = field[nodeB * 3];
            float y1 = field[nodeB * 3 + 1];
            float z1 = field[nodeB * 3 + 2];
            float x2 = field[nodeC * 3];
            float y2 = field[nodeC * 3 + 1];
            float z2 = field[nodeC * 3 + 2];
            float x3 = field[nodeD * 3];
            float y3 = field[nodeD * 3 + 1];
            float z3 = field[nodeD * 3 + 2];

            float detJ = (x1 - x0) * ((y2 - y0) * (z3 - z0) - (z2 - z0) * (y3 - y0)) -
                          (y1 - y0) * ((x2 - x0) * (z3 - z0) - (z2 - z0) * (x3 - x0)) +
                          (z1 - z0) * ((x2 - x0) * (y3 - y0) - (y2 - y0) * (x3 - x0));

            float dx = 1.0f / detJ * (
                (y1 - y0) * ((z2 - z0) * (x3 - x0) - (z3 - z0) * (x2 - x0)) -
                (z1 - z0) * ((x2 - x0) * (y3 - y0) - (y2 - y0) * (x3 - x0))
            );

            float dy = 1.0f / detJ * (
                (z1 - z0) * ((x2 - x0) * (y3 - y0) - (y2 - y0) * (x3 - x0)) -
                (x1 - x0) * ((y2 - y0) * (z3 - z0) - (z2 - z0) * (y3 - y0))
            );

            float dz = 1.0f / detJ * (
                (x1 - x0) * ((y2 - y0) * (z3 - z0) - (z2 - z0) * (y3 - y0)) -
                (y1 - y0) * ((x2 - x0) * (z3 - z0) - (z2 - z0) * (x3 - x0))
            );

            if (nodeA == node) {
                gradientX -= dx;
                gradientY -= dy;
                gradientZ -= dz;
            } else if (nodeB == node) {
                gradientX += dx;
                gradientY += dy;
                gradientZ += dz;
            } else if (nodeC == node) {
                gradientX -= dx;
                gradientY -= dy;
                gradientZ -= dz;
            } else if (nodeD == node) {
                gradientX += dx;
                gradientY += dy;
                gradientZ += dz;
            }
        }
    }

    gradients[node * 3] = gradientX;
    gradients[node * 3 + 1] = gradientY;
    gradients[node * 3 + 2] = gradientZ;
}
