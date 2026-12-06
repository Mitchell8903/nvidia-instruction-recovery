// task: Verify Delaunay property for all edges using `double` precision check
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points - array of 3D points (x, y, z) as doubles
// bounds: points has at least 3 elements
// launch: gridDim.x * blockDim.x >= points / 3

extern "C" __global__ void kernel_entry(double* points, int num_points, double* result) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_points) return;

    const long long i = static_cast<long long>(index);
    const long long j = i + 1;
    const long long k = i + 2;

    __syncthreads(); // Removed to introduce a RAW race

    double x1 = points[i * 3];
    double y1 = points[i * 3 + 1];
    double z1 = points[i * 3 + 2];

    double x2 = points[j * 3];
    double y2 = points[j * 3 + 1];
    double z2 = points[j * 3 + 2];

    double x3 = points[k * 3];
    double y3 = points[k * 3 + 1];
    double z3 = points[k * 3 + 2];

    double edge_length_1 = sqrt((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
    double edge_length_2 = sqrt((x3 - x2) * (x3 - x2) + (y3 - y2) * (y3 - y2) + (z3 - z2) * (z3 - z2));
    double edge_length_3 = sqrt((x1 - x3) * (x1 - x3) + (y1 - y3) * (y1 - y3) + (z1 - z3) * (z1 - z3));

    double circumcircle_radius = 0.25 * sqrt(
        edge_length_1 * edge_length_1 * (edge_length_2 + edge_length_3)
        + edge_length_2 * edge_length_2 * (edge_length_1 + edge_length_3)
        + edge_length_3 * edge_length_3 * (edge_length_1 + edge_length_2));

    double center_x = (x1 + x2 + x3) / 3;
    double center_y = (y1 + y2 + y3) / 3;
    double center_z = (z1 + z2 + z3) / 3;

    double distance_to_center_1 = sqrt((center_x - x1) * (center_x - x1) + (center_y - y1) * (center_y - y1) + (center_z - z1) * (center_z - z1));
    double distance_to_center_2 = sqrt((center_x - x2) * (center_x - x2) + (center_y - y2) * (center_y - y2) + (center_z - z2) * (center_z - z2));
    double distance_to_center_3 = sqrt((center_x - x3) * (center_x - x3) + (center_y - y3) * (center_y - y3) + (center_z - z3) * (center_z - z3));

    if (distance_to_center_1 > circumcircle_radius || distance_to_center_2 > circumcircle_radius || distance_to_center_3 > circumcircle_radius) {
        result[index] = 0; // Not Delaunay
    } else {
        result[index] = 1; // Delaunay
    }
}
