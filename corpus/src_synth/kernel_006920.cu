// task: Calculate forces for excluded 1-4 interactions (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pos: positions of particles (float*), f: force vector (double*), q: charges (float*), n: number of particles (int)
// bounds: pos and q are properly aligned and initialized, n > 0
// launch: at least one block with grid size of at least ceil(n/256) and block size of at least 256

__device__ double calculate_force(double dx, double dy, double dz, float charge1, float charge2) {
    return (charge1 * charge2 / (4.0 * M_PI)) * (dx * dx + dy * dy + dz * dz);
}

extern "C" __global__ void kernel_entry(const float* pos, double* f, const float* q, int n) {
    extern __shared__ char shared[];
    float* shared_pos = reinterpret_cast<float*>(shared);
    float* shared_q = reinterpret_cast<float*>(shared + 128 * sizeof(float));

    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    double fx = 0.0, fy = 0.0, fz = 0.0;

    for (int i = gid; i < n; i += blockDim.x * gridDim.x) {
        float px = pos[4 * i];
        float py = pos[4 * i + 1];
        float pz = pos[4 * i + 2];
        float qi = q[i];

        for (int j = 0; j < i; ++j) {
            float qx = shared_pos[4 * j];
            float qy = shared_pos[4 * j + 1];
            float qz = shared_pos[4 * j + 2];
            float qj = shared_q[j];

            double dx = px - qx;
            double dy = py - qy;
            double dz = pz - qz;

            fx += calculate_force(dx, dy, dz, qi, qj);
            fy += calculate_force(dy, dx, dz, qi, qj);
            fz += calculate_force(dz, dx, dy, qi, qj);
        }
    }

    __syncthreads();

    if (threadIdx.x < 128) {
        shared_pos[4 * threadIdx.x] = pos[4 * gid];
        shared_pos[4 * threadIdx.x + 1] = pos[4 * gid + 1];
        shared_pos[4 * threadIdx.x + 2] = pos[4 * gid + 2];
        shared_q[threadIdx.x] = q[gid];
    }

    __syncthreads();

    for (int i = blockDim.x / 2; i > 0; i >>= 1) {
        if (threadIdx.x < i) {
            float px = shared_pos[4 * (threadIdx.x + i)];
            float py = shared_pos[4 * (threadIdx.x + i) + 1];
            float pz = shared_pos[4 * (threadIdx.x + i) + 2];
            float qi = shared_q[threadIdx.x + i];

            double dx = px - pos[4 * gid];
            double dy = py - pos[4 * gid + 1];
            double dz = pz - pos[4 * gid + 2];

            fx += calculate_force(dx, dy, dz, qi, q[gid]);
            fy += calculate_force(dy, dx, dz, qi, q[gid]);
            fz += calculate_force(dz, dx, dy, qi, q[gid]);
        }
    }

    // Introduce barrier divergence
    if (threadIdx.x < n / 2) {
        __syncthreads();
    }

    __syncthreads();

    if (gid < n) {
        f[3 * gid] = fx;
        f[3 * gid + 1] = fy;
        f[3 * gid + 2] = fz;
    }
}
