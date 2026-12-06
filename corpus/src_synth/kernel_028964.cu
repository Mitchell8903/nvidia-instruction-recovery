// task: Point cloud label points by tree polygons (float, point-in-polygon 3D extrusion)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   points: input point cloud, Nx3 float array
//         polygons: input polygon vertices, MxNx3 float array
//         labels: output labels for each point, N int array
// bounds: points has at least 1 point, polygons has at least 1 vertex, labels has at least 1 element
// launch: grid-stride loop over points, shared memory for polygon data

extern "C" __global__ void kernel_entry(float* points, float* polygons, int* labels, int N, int M) {
    const int point_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_idx >= N) return;

    __shared__ float shared_poly[3 * 128]; // Assuming max 128 vertices per polygon
    if (threadIdx.x < M * 3) {
        shared_poly[threadIdx.x] = polygons[threadIdx.x];
    }
    __syncthreads();

    int label = -1;
    for (int poly_idx = 0; poly_idx < M && label == -1; ++poly_idx) {
        const float* poly = &shared_poly[poly_idx * 3];

        bool inside = false;
        for (int j = 2, k = 0; j < M * 3; k = j++) {
            if (((poly[j] <= points[point_idx] && points[point_idx] < poly[k]) ||
                 (poly[k] <= points[point_idx] && points[point_idx] < poly[j])) &&
                (points[point_idx + 1] > (poly[j + 2] - poly[j]) * (points[point_idx] - poly[j])
                                         / (poly[k + 2] - poly[k]) + poly[j + 1])) {
                inside = !inside;
            }
        }

        if (inside) label = poly_idx + 1; // Injected oob_write vulnerability
    }

    labels[point_idx] = label;
}
