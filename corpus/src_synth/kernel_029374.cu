// task: Compute per-vertex average edge length (float) using half-edge data from shared memory
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos - vertex positions [in], he - half-edge indices [in], numVertices - number of vertices [in]
// bounds: pos is a pointer to an array of floats with at least 3 * numVertices elements, he is a pointer to an array of ints with at least 6 * (numVertices - 1) elements, numVertices > 0
// launch: grid-stride loop over vertices

__device__ float edgeLength(float* pos, int he[2], int vIndex) {
    return sqrtf(powf(pos[he[0] * 3 + vIndex % 3] - pos[he[1] * 3 + (vIndex / 3 + 1) % 3], 2) +
                powf(pos[he[0] * 3 + (vIndex + 1) % 3] - pos[he[1] * 3 + vIndex % 3], 2) +
                powf(pos[he[0] * 3 + ((vIndex / 3 + 1) + 1) % 3] - pos[he[1] * 3 + (vIndex + 1) % 3], 2));
}

extern "C" __global__ void kernel_entry(float* pos, int* he, float* avgEdgeLengths, int numVertices) {
    int vId = blockIdx.x * blockDim.x + threadIdx.x;
    if (vId >= numVertices) return;

    float sumLengths = 0.0f;
    int numEdges = 0;

    for (int i = he[2 * vId]; i != -1; i = he[3 * i + 5]) {
        sumLengths += edgeLength(pos, &he[3 * i], vId);
        numEdges++;
    }

    avgEdgeLengths[vId] = numEdges > 0 ? sumLengths / numEdges : 0.0f;
}
