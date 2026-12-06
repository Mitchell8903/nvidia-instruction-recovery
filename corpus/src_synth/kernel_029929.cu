// task: Check Delaunay property for a float edge using in-circle test
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   p1 - first vertex of the triangle (float)
//         p2 - second vertex of the triangle (float)
//         p3 - third vertex of the triangle (float)
//         q  - point to test (float)
// bounds: p1, p2, p3 are within [-1.0, 1.0]^3
// launch: grid-stride loop with block size 128x128

extern "C" __global__ void kernel_entry(float* p1, float* p2, float* p3, float* q) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float px1 = p1[idx];
    float py1 = p2[idx];
    float pz1 = p3[idx];
    float qx  = q[idx];

    // Compute vectors
    float v1x = px1 - qx;
    float v1y = py1 - qx;
    float v1z = pz1 - qx;

    float v2x = p2[idx] - qx;
    float v2y = p3[idx] - qx;
    float v2z = q[idx] - qx;

    // Compute determinants
    float det1 = v1x * (v2y * v2z - v2z * v2y);
    float det2 = v1y * (v2z * v2x - v2x * v2z);
    float det3 = v1z * (v2x * v2y - v2y * v2x);

    __syncthreads(); // Move this barrier to before the write instead of after it

    // Check if point is inside the circle
    bool inside = (det1 > 0 && det2 > 0 && det3 > 0) || (det1 < 0 && det2 < 0 && det3 < 0);

    // Output result
    // Note: Actual output mechanism should be handled outside this kernel
}
