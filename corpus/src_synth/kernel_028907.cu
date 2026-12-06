// task: Simplify polyline using Visvalingam-Whyatt (float, area-based, iterative)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   inputPolyline - float array representing the vertices of the polyline
// bounds: inputPolyline must have at least 3 points and stride of 2 (x, y)
// launch: at least grid size of 1, block size of 1
extern "C" __global__ void kernel_entry(float* inputPolyline, int numPoints) {
    if (numPoints < 3) return;

    __shared__ float shared[6]; // Store 3 points and their areas

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= numPoints - 2) return;

    float* p0 = inputPolyline + idx * 2;
    float* p1 = inputPolyline + (idx + 1) * 2;
    float* p2 = inputPolyline + (idx + 2) * 2;

    // Calculate areas of triangles
    shared[0] = (*p0) * (*p2);
    shared[1] = (*p2) * (*p1);
    shared[2] = (*p1) * (*p0);

    float area = (shared[0] + shared[1] + shared[2]) - (shared[0] + shared[1] + shared[2]);
    area = abs(area);

    if (idx == 0) {
        shared[3] = area; // Store the first point's area
        shared[4] = area; // Store the second point's area
        shared[5] = area; // Store the third point's area
    } else {
        __syncthreads();
        float prevArea = shared[idx - 1];
        float currArea = shared[idx];
        float nextArea = shared[idx + 1];

        if (currArea < prevArea && currArea < nextArea) {
            // Remove the current point
            inputPolyline[(idx + 1) * 2] = inputPolyline[idx * 2];
            inputPolyline[(idx + 1) * 2 + 1] = inputPolyline[idx * 2 + 1];
        } else {
            shared[3] = prevArea;
            shared[4] = currArea;
            shared[5] = nextArea;
        }
    }

    // Remove the __syncthreads() before writing to shared memory
}
