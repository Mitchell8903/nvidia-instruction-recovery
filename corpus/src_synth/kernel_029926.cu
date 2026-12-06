// task: Compute 2D in-circle test for double points (p1, p2, p3, p4)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   p1x - x-coordinate of point 1
//         p1y - y-coordinate of point 1
//         p2x - x-coordinate of point 2
//         p2y - y-coordinate of point 2
//         p3x - x-coordinate of point 3
//         p3y - y-coordinate of point 3
//         p4x - x-coordinate of point 4
//         p4y - y-coordinate of point 4
// bounds: 0 <= idx < N, where N is the number of points
// launch: grid-stride loop over points

__device__ bool in_circle(double px1, double py1, double px2, double py2, double px3, double py3, double px4, double py4) {
    return (px1 * px1 + py1 * py1 <= px4 * px4 + py4 * py4) &&
           (px2 * px2 + py2 * py2 <= px4 * px4 + py4 * py4) &&
           (px3 * px3 + py3 * py3 <= px4 * px4 + py4 * py4);
}

extern "C" __global__ void kernel_entry(double* p1x, double* p1y, double* p2x, double* p2y, double* p3x, double* p3y, double* p4x, double* p4y, bool* result, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N)) return;

    __shared__ double shared_p1x, shared_p1y, shared_p2x, shared_p2y, shared_p3x, shared_p3y, shared_p4x, shared_p4y;
    shared_p1x = p1x[idx];
    shared_p1y = p1y[idx];
    shared_p2x = p2x[idx];
    shared_p2y = p2y[idx];
    shared_p3x = p3x[idx];
    shared_p3y = p3y[idx];
    shared_p4x = p4x[idx];
    shared_p4y = p4y[idx];

    bool is_in_circle = in_circle(shared_p1x, shared_p1y, shared_p2x, shared_p2y, shared_p3x, shared_p3y, shared_p4x, shared_p4y);
    result[idx] = is_in_circle;
}
