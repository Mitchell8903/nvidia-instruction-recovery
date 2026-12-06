// task: SGM path aggregation (double, 4 directions, P1/P2 from constant memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input data array, out: output array, p1: pointer to P1 constants, p2: pointer to P2 constants
// bounds: in and out have size [gridDim.x * blockDim.x], p1 and p2 are constant memory arrays
// launch: gridDim.x = blockDim.x, 1D block

__device__ double calculate_distance(double x1, double y1, double x2, double y2) {
    return sqrt((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(const double* in, double* out, const double* p1, const double* p2) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    double sum = 0.0;
    for (int dir = 0; dir < 4; ++dir) {
        double x1, y1, x2, y2;
        switch (dir) {
            case 0: x1 = p1[0]; y1 = p1[1]; x2 = in[idx * 2]; y2 = in[idx * 2 + 1]; break;
            case 1: x1 = p2[0]; y1 = p2[1]; x2 = in[idx * 2]; y2 = in[idx * 2 + 1]; break;
            case 2: x1 = in[idx * 2]; y1 = in[idx * 2 + 1]; x2 = p1[0]; y2 = p1[1]; break;
            case 3: x1 = in[idx * 2]; y1 = in[idx * 2 + 1]; x2 = p2[0]; y2 = p2[1]; break;
        }
        sum += calculate_distance(x1, y1, x2, y2);
    }

    if (threadIdx.x % 2 == 0) __syncthreads(); // Divergent barrier
    out[idx] = sum / 4.0;
}
