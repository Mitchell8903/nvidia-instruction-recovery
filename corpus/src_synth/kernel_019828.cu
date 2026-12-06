// task: Compute dihedral angles from four atom positions (double precision).
// injection_type: safe

// args:   pos1, pos2, pos3, pos4: Positions of four atoms in double precision
// bounds: pos1, pos2, pos3, pos4 are valid pointers to 3D vectors
// launch: At least one block and one thread per atom position set

extern "C" __global__ void kernel_entry(double* pos1, double* pos2, double* pos3, double* pos4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < 4) {
        double x1 = pos1[idx];
        double y1 = pos1[idx + 3];
        double z1 = pos1[idx + 6];

        double x2 = pos2[idx];
        double y2 = pos2[idx + 3];
        double z2 = pos2[idx + 6];

        double x3 = pos3[idx];
        double y3 = pos3[idx + 3];
        double z3 = pos3[idx + 6];

        double x4 = pos4[idx];
        double y4 = pos4[idx + 3];
        double z4 = pos4[idx + 6];

        double v1x = x2 - x1;
        double v1y = y2 - y1;
        double v1z = z2 - z1;

        double v2x = x3 - x2;
        double v2y = y3 - y2;
        double v2z = z3 - z2;

        double v3x = x4 - x3;
        double v3y = y4 - y3;
        double v3z = z4 - z3;

        double dot12 = v1x * v2x + v1y * v2y + v1z * v2z;
        double norm12 = sqrt(v1x * v1x + v1y * v1y + v1z * v1z);
        double norm23 = sqrt(v2x * v2x + v2y * v2y + v2z * v2z);

        double cosA = dot12 / (norm12 * norm23);
        double A = acos(cosA);

        double cross12_x = v1y * v2z - v1z * v2y;
        double cross12_y = v1z * v2x - v1x * v2z;
        double cross12_z = v1x * v2y - v1y * v2x;

        double dot32 = v2x * v3x + v2y * v3y + v2z * v3z;
        double norm32 = sqrt(v3x * v3x + v3y * v3y + v3z * v3z);

        double cosB = dot32 / (norm23 * norm32);
        double B = acos(cosB);

        double cross32_x = v3y * v2z - v3z * v2y;
        double cross32_y = v3z * v2x - v3x * v2z;
        double cross32_z = v3x * v2y - v3y * v2x;

        double dot_crosses = cross12_x * cross32_x + cross12_y * cross32_y + cross12_z * cross32_z;
        double norm_crosses = sqrt(cross12_x * cross12_x + cross12_y * cross12_y + cross12_z * cross12_z) *
                               sqrt(cross32_x * cross32_x + cross32_y * cross32_y + cross32_z * cross32_z);

        double cosD = dot_crosses / (norm_crosses);
        double D = acos(cosD);

        if (dot12 * dot32 < 0) {
            D = -D;
        }

        // Store the result in a shared array
        __shared__ double results[4];
        results[threadIdx.x] = D;

        __syncthreads();

        if (threadIdx.x == 0) {
            pos1[idx + 9] = results[0];
        }
    }
}
