// task: Compute point cloud total volume (float3, convex hull approximation, using `double` precision)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   points - input point cloud of float3, n - number of points
// bounds: 1 <= n <= 65535
// launch: min(256, block_size) threads per block

__device__ double det(double a, double b, double c, double d, double e, double f, double g, double h, double i) {
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
}

__device__ double calculateVolume(const float3& p1, const float3& p2, const float3& p3) {
    double x1 = p1.x, y1 = p1.y, z1 = p1.z;
    double x2 = p2.x, y2 = p2.y, z2 = p2.z;
    double x3 = p3.x, y3 = p3.y, z3 = p3.z;
    return fabs(det(x1, y1, z1, x2, y2, z2, x3, y3, z3)) / 6.0;
}

extern "C" __global__ void kernel_entry(float* points, int n) {
    double volume = 0.0;

    // Grid-stride loop
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        // Calculate volume contribution from the current point and two previous points
        if (i > 1) {
            volume += calculateVolume(make_float3(points[i * 3], points[i * 3 + 1], points[i * 3 + 2]),
                                      make_float3(points[(i - 1) * 3], points[(i - 1) * 3 + 1], points[(i - 1) * 3 + 2]),
                                      make_float3(points[(i - 2) * 3], points[(i - 2) * 3 + 1], points[(i - 2) * 3 + 2]));
        }
    }

    // Write result to global memory
    extern __shared__ double shared_volume[];
    shared_volume[threadIdx.x] = volume;

    if (threadIdx.x < blockDim.x / 4) {
        __syncthreads();
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_volume[threadIdx.x] += shared_volume[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        points[blockIdx.x * sizeof(double)] = shared_volume[0];
    }
}
