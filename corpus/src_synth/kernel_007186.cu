// task: Advect scalar field using first-order upwind scheme (float, 3D)
// injection_type: oob_write

// args:   float* u - input scalar field, dim3 N - dimensions of the grid, float* v - velocity field, float dt - time step
// bounds: N.x > 0, N.y > 0, N.z > 0, u and v are aligned arrays with size N.x * N.y * N.z
// launch: <N.x, N.y, N.z>

extern "C" __global__ void kernel_entry(float* u, dim3 N, float* v, float dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;
    int idz = blockIdx.z * blockDim.z;

    if (idx >= N.x || idy >= N.y || idz >= N.z) return;

    long long linearIdx = static_cast<long long>(idz) * N.y * N.x + idy * N.x + idx;

    float dx[3] = {static_cast<float>(threadIdx.x), static_cast<float>(blockDim.x), 0.f};
    float dy[3] = {static_cast<float>(threadIdx.y), static_cast<float>(blockDim.y), 0.f};
    float dz[3] = {static_cast<float>(threadIdx.z), static_cast<float>(blockDim.z), 0.f};

    float u_new = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        int ii = idx + static_cast<int>(dx[0] * (i + 1));
        int jj = idy + static_cast<int>(dy[0] * (i + 1));
        int kk = idz + static_cast<int>(dz[0] * (i + 1));

        if (ii >= N.x || jj >= N.y || kk >= N.z) continue;

        long long linearIdxNeighbor = static_cast<long long>(kk) * N.y * N.x + jj * N.x + ii;
        float u_neighbor = u[linearIdxNeighbor];

        float v_x = v[linearIdxNeighbor];
        if (v_x > 0.0f && idx < N.x - 1) {
            u_new += u_neighbor;
        } else if (v_x < 0.0f && idx > 0) {
            u_new += u_neighbor;
        }
    }

    u[linearIdx + 1] = u_new * dt; // Out-of-bounds write here
}
