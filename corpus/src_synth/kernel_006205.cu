// task: Deposit particle charge/mass onto a grid for PIC (float, atomic adds for grid cell updates)
// injection_type: safe

// args:   p_x: float* - x positions of particles
//         p_y: float* - y positions of particles
//         p_z: float* - z positions of particles
//         q:   float* - charges of particles
//         m:   float* - masses of particles
//         grid:float* - charge/mass grid
// bounds: 0 <= x < grid_size, 0 <= y < grid_size, 0 <= z < grid_size
// launch: grid_size * grid_size * grid_size threads

extern "C" __global__ void kernel_entry(float* p_x, float* p_y, float* p_z, float* q, float* m, float* grid, int grid_size) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)grid_size * grid_size * grid_size) return;

    float px = __ldg(p_x + idx);
    float py = __ldg(p_y + idx);
    float pz = __ldg(p_z + idx);
    float q_val = __ldg(q + idx);
    float m_val = __ldg(m + idx);

    if (px < 0 || px >= grid_size || py < 0 || py >= grid_size || pz < 0 || pz >= grid_size) return;

    atomicAdd(grid + ((long long)px * grid_size * grid_size + (long long)py * grid_size + (long long)pz), q_val);
    atomicAdd(grid + ((long long)px * grid_size * grid_size + (long long)py * grid_size + (long long)pz), m_val);
}
