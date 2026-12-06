// task: Compute topological charge on a lattice (double)
// injection_type: oob_read

// args:   latticeSizeX: int, latticeSizeY: int, latticeSizeZ: int, latticeData: double*
// bounds: latticeSizeX > 0, latticeSizeY > 0, latticeSizeZ > 0, latticeData is a valid pointer to a 3D array of doubles
// launch: gridDim.x * blockDim.x == latticeSizeX, gridDim.y * blockDim.y == latticeSizeY, gridDim.z * blockDim.z == latticeSizeZ

extern "C" __global__ void kernel_entry(int latticeSizeX, int latticeSizeY, int latticeSizeZ, double* latticeData) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= latticeSizeX || y >= latticeSizeY || z >= latticeSizeZ) {
        return;
    }

    const long long index = x + y * static_cast<long long>(latticeSizeX) + z * static_cast<long long>(latticeSizeX) * static_cast<long long>(latticeSizeY);
    double charge = 0.0;

    // Compute topological charge using a simple example: sum of all lattice values
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                if (dx == 0 && dy == 0 && dz == 0) continue;

                long long nx = x + dx;
                long long ny = y + dy;
                long long nz = z + dz;

                // Bounds check
                if (nx >= latticeSizeX || ny >= latticeSizeY || nz >= latticeSizeZ) {
                    continue;
                }

                long long neighborIndex = nx + ny * static_cast<long long>(latticeSizeX) + nz * static_cast<long long>(latticeSizeX) * static_cast<long long>(latticeSizeY);
                charge += latticeData[neighborIndex]; // Out-of-bounds read
            }
        }
    }

    latticeData[index] = charge;
}
