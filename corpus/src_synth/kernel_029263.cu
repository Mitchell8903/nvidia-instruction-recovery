// task: Compute the mean curvature for a triangular mesh generated from points (float, average of edge-based curvature)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points: pointer to array of vertex positions
//         numVertices: number of vertices in the mesh
//         indices: pointer to array of triangle indices
//         numTriangles: number of triangles in the mesh
// bounds: points must be aligned to 4 bytes, indices are valid within their arrays
// launch: numBlocks * blockDim.x = numVertices
extern "C" __global__ void kernel_entry(float* points, int numVertices, unsigned int* indices, int numTriangles) {
    int vertexIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertexIndex >= numVertices) return;

    float sumCurvature = 0.0f;
    for (int t = 0; t < numTriangles; ++t) {
        unsigned int i1, i2, i3;
        i1 = indices[t * 3 + 0];
        i2 = indices[t * 3 + 1];
        i3 = indices[t * 3 + 2];

        if (i1 == vertexIndex || i2 == vertexIndex || i3 == vertexIndex) {
            float x1, y1, z1;
            float x2, y2, z2;
            float x3, y3, z3;

            // Load neighboring vertices
            if (i1 != vertexIndex) {
                x1 = points[i1 * 4 + 0];
                y1 = points[i1 * 4 + 1];
                z1 = points[i1 * 4 + 2];
            }
            if (i2 != vertexIndex) {
                x2 = points[i2 * 4 + 0];
                y2 = points[i2 * 4 + 1];
                z2 = points[i2 * 4 + 2];
            }
            if (i3 != vertexIndex) {
                x3 = points[i3 * 4 + 0];
                y3 = points[i3 * 4 + 1];
                z3 = points[i3 * 4 + 2];
            }

            // Calculate edge vectors
            float e1x, e1y, e1z;
            float e2x, e2y, e2z;
            if (i1 == vertexIndex) {
                e1x = x2 - x3;
                e1y = y2 - y3;
                e1z = z2 - z3;
            } else if (i2 == vertexIndex) {
                e1x = x3 - x1;
                e1y = y3 - y1;
                e1z = z3 - z1;
            } else {
                e1x = x1 - x2;
                e1y = y1 - y2;
                e1z = z1 - z2;
            }

            if (i2 == vertexIndex) {
                e2x = x3 - x1;
                e2y = y3 - y1;
                e2z = z3 - z1;
            } else if (i3 == vertexIndex) {
                e2x = x1 - x3;
                e2y = y1 - y3;
                e2z = z1 - z3;
            } else {
                e2x = x3 - x2;
                e2y = y3 - y2;
                e2z = z3 - z2;
            }

            // Calculate normal vectors of the adjacent faces
            float n1x, n1y, n1z;
            float n2x, n2y, n2z;
            if (i1 != vertexIndex) {
                float a = x2 - x1;
                float b = y2 - y1;
                float c = z2 - z1;
                float d = x3 - x1;
                float e = y3 - y1;
                float f = z3 - z1;
                n1x = b * f - c * e;
                n1y = c * a - d * f;
                n1z = d * e - b * a;
            }
            if (i2 != vertexIndex) {
                float a = x3 - x2;
                float b = y3 - y2;
                float c = z3 - z2;
                float d = x1 - x2;
                float e = y1 - y2;
                float f = z1 - z2;
                n2x = b * f - c * e;
                n2y = c * a - d * f;
                n2z = d * e - b * a;
            }
            if (i3 != vertexIndex) {
                float a = x1 - x3;
                float b = y1 - y3;
                float c = z1 - z3;
                float d = x2 - x3;
                float e = y2 - y3;
                float f = z2 - z3;
                n1x = b * f - c * e;
                n1y = c * a - d * f;
                n1z = d * e - b * a;
            }

            // Calculate the mean curvature at this vertex
            sumCurvature += (n1x + n2x) / 2.0f;
        }
    }

    __shared__ float sharedSum[256];
    int tid = threadIdx.x;
    sharedSum[tid] = sumCurvature / 3.0f; // Average of three triangles

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sharedSum[tid] += sharedSum[tid + s];
        }
    }

    if (tid == 0) {
        points[vertexIndex * 4 + 3] = sharedSum[0]; // Store mean curvature
    }
}
