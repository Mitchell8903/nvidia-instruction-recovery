// task: Compute normal vectors for a point cloud (k-nearest neighbors, float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   points - input array of 3D points, normals - output array of normal vectors
// bounds: points and normals are non-null pointers with sufficient memory allocated
// launch: numPoints > 0, k >= 1
extern "C" __global__ void kernel_entry(float* points, float* normals, int numPoints, int k) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numPoints) {
        float point[3];
        point[0] = points[idx * 3];
        point[1] = points[idx * 3 + 1];
        point[2] = points[idx * 3 + 2];

        // Find k-nearest neighbors
        float minDistSquared = 1e9;
        int closestIdx = -1;
        for (int i = 0; i < numPoints; ++i) {
            if (i != idx) {
                float dx = points[i * 3] - point[0];
                float dy = points[i * 3 + 1] - point[1];
                float dz = points[i * 3 + 2] - point[2];
                float distSquared = dx * dx + dy * dy + dz * dz;
                if (distSquared < minDistSquared) {
                    minDistSquared = distSquared;
                    closestIdx = i;
                }
            }
        }

        // Compute normal vector using the cross product of two edges
        float edge1[3];
        edge1[0] = points[(closestIdx + 1) % numPoints * 3] - point[0];
        edge1[1] = points[(closestIdx + 1) % numPoints * 3 + 1] - point[1];
        edge1[2] = points[(closestIdx + 1) % numPoints * 3 + 2] - point[2];

        float edge2[3];
        edge2[0] = points[(closestIdx + 2) % numPoints * 3] - point[0];
        edge2[1] = points[(closestIdx + 2) % numPoints * 3 + 1] - point[1];
        edge2[2] = points[(closestIdx + 2) % numPoints * 3 + 2] - point[2];

        float normal[3];
        normal[0] = edge1[1] * edge2[2] - edge1[2] * edge2[1];
        normal[1] = edge1[2] * edge2[0] - edge1[0] * edge2[2];
        normal[2] = edge1[0] * edge2[1] - edge1[1] * edge2[0];

        // Normalize the normal vector
        float norm = sqrtf(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]);
        if (norm > 1e-6) {
            normals[idx * 3] = normal[0] / norm;
            normals[idx * 3 + 1] = normal[1] / norm;
            normals[idx * 3 + 2] = normal[2] / norm;
        } else {
            normals[idx * 3] = 0.0f;
            normals[idx * 3 + 1] = 0.0f;
            normals[idx * 3 + 2] = 0.0f;
        }

        __syncthreads(); // Introducing barrier divergence
    }
}
