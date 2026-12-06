// task: Evaluate smoothness of a 3D path using curvature calculation (double).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_path: Input 3D path points as an array of doubles, [x, y, z]
// bounds: Assume each point is a triple of doubles, no negative indices.
// launch: Any grid and block size

extern "C" __global__ void kernel_entry(const double* d_path, double* d_curvature, int num_points) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_points - 2) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        
        double x0 = d_path[idx * 3];
        double y0 = d_path[idx * 3 + 1];
        double z0 = d_path[idx * 3 + 2];

        double x1 = d_path[(idx + 1) * 3];
        double y1 = d_path[(idx + 1) * 3 + 1];
        double z1 = d_path[(idx + 1) * 3 + 2];

        double x2 = d_path[(idx + 2) * 3];
        double y2 = d_path[(idx + 2) * 3 + 1];
        double z2 = d_path[(idx + 2) * 3 + 2];

        double v1x = x1 - x0;
        double v1y = y1 - y0;
        double v1z = z1 - z0;

        double v2x = x2 - x0;
        double v2y = y2 - y0;
        double v2z = z2 - z0;

        double e1 = sqrt(v1x * v1x + v1y * v1y + v1z * v1z);
        double e2 = sqrt(v2x * v2x + v2y * v2y + v2z * v2z);

        double v1xn = v1x / e1;
        double v1yn = v1y / e1;
        double v1zn = v1z / e1;

        double v2xn = v2x / e2;
        double v2yn = v2y / e2;
        double v2zn = v2z / e2;

        double d1 = sqrt((v1xn - v2xn) * (v1xn - v2xn) + 
                         (v1yn - v2yn) * (v1yn - v2yn) +
                         (v1zn - v2zn) * (v1zn - v2zn));

        double k = d1 / (e1 + e2);

        d_curvature[idx] = k;
    }
}
