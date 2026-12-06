// task: Deposit `double` particle current density components onto a staggered grid.
// injection_type: waw_data_race

// args:   p: pointer to particle positions, q: pointer to particle currents, d: dimensions of the grid
// bounds: 0 <= p[i] < d[i] for all i; q[i] is a double array with 3 components
// launch: gridDim.x * blockDim.x >= num_particles

extern "C" __global__ void kernel_entry(double* p, double* q, int* d) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < d[0] * d[1] * d[2]) {
        double x = p[idx * 3];
        double y = p[idx * 3 + 1];
        double z = p[idx * 3 + 2];

        int ix = static_cast<int>(x);
        int iy = static_cast<int>(y);
        int iz = static_cast<int>(z);

        if (ix >= 0 && ix < d[0] - 1 &&
            iy >= 0 && iy < d[1] - 1 &&
            iz >= 0 && iz < d[2] - 1) {
            double wx = x - ix;
            double wy = y - iy;
            double wz = z - iz;

            // Interpolate weights
            double w000 = (1.0 - wx) * (1.0 - wy) * (1.0 - wz);
            double w100 = wx * (1.0 - wy) * (1.0 - wz);
            double w010 = (1.0 - wx) * wy * (1.0 - wz);
            double w110 = wx * wy * (1.0 - wz);
            double w001 = (1.0 - wx) * (1.0 - wy) * wz;
            double w101 = wx * (1.0 - wy) * wz;
            double w011 = (1.0 - wx) * wy * wz;
            double w111 = wx * wy * wz;

            // Deposit current onto grid
            q[(ix + 0) * d[1] * d[2] + iy * d[2] + iz] += q[idx * 3] * w000;  // Non-atomic write
            q[(ix + 1) * d[1] * d[2] + iy * d[2] + iz] += q[idx * 3] * w100;  // Non-atomic write
            q[(ix + 0) * d[1] * d[2] + (iy + 1) * d[2] + iz] += q[idx * 3] * w010;  // Non-atomic write
            q[(ix + 1) * d[1] * d[2] + (iy + 1) * d[2] + iz] += q[idx * 3] * w110;  // Non-atomic write
            q[(ix + 0) * d[1] * d[2] + iy * d[2] + (iz + 1)] += q[idx * 3] * w001;  // Non-atomic write
            q[(ix + 1) * d[1] * d[2] + iy * d[2] + (iz + 1)] += q[idx * 3] * w101;  // Non-atomic write
            q[(ix + 0) * d[1] * d[2] + (iy + 1) * d[2] + (iz + 1)] += q[idx * 3] * w011;  // Non-atomic write
            q[(ix + 1) * d[1] * d[2] + (iy + 1) * d[2] + (iz + 1)] += q[idx * 3] * w111;  // Non-atomic write
        }
    }
}
