// task: Perform 2D point-in-triangle collision detection (float2)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points - array of points to test, triangles - array of triangles, numPoints - number of points, numTriangles - number of triangles, results - output array for results
// bounds: points and triangles arrays are properly allocated with numPoints*numVertices and numTriangles*3 floats respectively. Results array is properly allocated with numPoints bools.
// launch: at least 1 thread per point; threads may be unbalanced.

extern "C" __global__ void kernel_entry(float2* points, float2* triangles, int numPoints, int numTriangles, bool* results) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= numPoints) return;

    float2 p = points[idx];
    float2 v1 = triangles[idx * 3];
    float2 v2 = triangles[idx * 3 + 1];
    float2 v3 = triangles[idx * 3 + 2];

    // Edge AB
    float2 vAB = {v2.x - v1.x, v2.y - v1.y};
    float2 vAP = {p.x - v1.x, p.y - v1.y};
    float det1 = vAB.x * vAP.y - vAB.y * vAP.x;

    // Edge BC
    float2 vBC = {v3.x - v2.x, v3.y - v2.y};
    float2 vBP = {p.x - v2.x, p.y - v2.y};
    float det2 = vBC.x * vBP.y - vBC.y * vBP.x;

    // Edge CA
    float2 vCA = {v1.x - v3.x, v1.y - v3.y};
    float2 vCP = {p.x - v3.x, p.y - v3.y};
    float det3 = vCA.x * vCP.y - vCA.y * vCP.x;

    // Swap the order of the read and write
    bool inside;
    if ((det1 > 0.0f && det2 > 0.0f && det3 > 0.0f) || (det1 < 0.0f && det2 < 0.0f && det3 < 0.0f)) {
        inside = true;
    } else {
        inside = false;
    }

    results[idx] = inside; // This line is safe as it does not introduce a race
}
