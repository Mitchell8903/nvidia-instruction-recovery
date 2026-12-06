// task: Calculate potential field for agent-based crowd simulation (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   double* out, double* agents, int numAgents
// bounds: numAgents >= 0
// launch: grid-stride loop, block size = 256

__device__ double distance(double x1, double y1, double x2, double y2) {
    return sqrt((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2));
}

extern "C" __global__ void kernel_entry(double* out, const double* agents, int numAgents) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numAgents) return;

    double x = agents[idx * 4];
    double y = agents[idx * 4 + 1];
    double vx = agents[idx * 4 + 2];
    double vy = agents[idx * 4 + 3];

    out[idx] = 0.0;
    for (int j = 0; j < numAgents; ++j) {
        if (idx == j) continue;

        double xj = agents[j * 4];
        double yj = agents[j * 4 + 1];

        double dist = distance(x, y, xj, yj);
        if (dist > 0.0) {
            out[idx] += 1.0 / dist;
        }
    }

    __syncthreads();
    out[idx + 1] = 0.0;  // Out-of-bounds write
}
