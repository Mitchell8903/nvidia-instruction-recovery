// task: Interpolate N trajectory waypoints using cubic splines (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   waypoints - array of 3D positions for N waypoints [N][3]
// bounds: N > 0, waypoints are in global memory
// launch: grid-stride loop with N threads per block

__device__ double cubic_spline(double x0, double x1, double x2, double x3, double t) {
    const double h = 1.0;
    const double t2 = t * t;
    const double t3 = t2 * t;

    return ((-t3 + 2 * t2 - t) * x0 +
            (3 * t3 - 5 * t2 + 2) * x1 +
            (-3 * t3 + 4 * t2 + t) * x2 +
             (t3 - t2) * x3) / (6 * h);
}

extern "C" __global__ void kernel_entry(const double* waypoints, double* output, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        if (idx == 0) {
            output[idx] = waypoints[idx];
        } else if (idx == N - 1) {
            output[idx] = waypoints[idx];
        } else {
            const double x0 = waypoints[idx - 1];
            const double x1 = waypoints[idx];
            const double x2 = waypoints[idx + 1];
            const double x3 = waypoints[idx + 2];
            const double t = (double)idx / (N - 1);
            
            output[idx] = cubic_spline(x0, x1, x2, x3, t);
        }
    }

    if (threadIdx.x < N / 2) {
        __syncthreads();  // Injected barrier-divergence bug
    }
}
